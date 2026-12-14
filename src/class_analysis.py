"""E16: feature effects class by class, instead of over the whole (mostly 5-6) data set.

Pooled statistics are dominated by classes 5 and 6 (82% of the wines), so a feature that matters only at the
edges (e.g. separating 7 from 8) can vanish in them. Here every analysis is done per class or per boundary:

    profile     mean z-score of every feature in every class, with 95% CIs
    boundary    for each adjacent pair of classes (3|4, 4|5, 5|6, 6|7, 7|8), restricted to the wines of those two
                classes:
                  - univariate AUC of every feature (0.5 = no separation; >0.5 = higher in the upper class),
                    with Hanley-McNeil 95% CIs
                  - a dedicated LightGBM classifier, 5-fold CV AUC: all features / alcohol only / without alcohol
                  - its TreeSHAP share per feature
                  - the AUC of the global lgbm_reg OOF score on the same pair: does a boundary-specific model
                    find anything the global model misses?
    one_vs_rest each class against all other wines: 5-fold CV AUC of a LightGBM classifier (all features), and the
                KS test of the class's alcohol distribution against the pooled 5-7 wines. Can a rare class be
                recognised at all?
    class_shap  mean signed TreeSHAP of lgbm_reg per feature among the wines of each class: how far each
                feature moves the prediction of a typical class-k wine, and how far the prediction falls short of k

Writes results/class_profile.csv, class_one_vs_rest.csv, class_alcohol_bands.csv, class_boundary_features.csv, class_boundary_models.csv, class_shap.csv,
figures/classes/*.png.
Usage:  python src/class_analysis.py        (about 1 minute)
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier, LGBMRegressor  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE, OOF_DIR  # noqa: E402
from common import FEATURES, ROOT, TARGET, load_data  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "classes"
PAIRS = [(3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]
# pair models see as few as 546 wines (3|4), so leaves may be smaller than in LGBM_BASE (min 100)
PAIR_PARAMS = dict(LGBM_BASE, min_child_samples=20)
BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#e7e7e7"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#ececec", "#f4a77f", "#c4501b"])


def style(ax, grid="both"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def profile(X, y):
    z = (X - X.mean()) / X.std()
    rows = []
    for c in np.unique(y):
        zc = z[y == c]
        se = zc.std() / np.sqrt(len(zc))
        for f in FEATURES:
            rows.append(dict(quality=c, n=len(zc), feature=f, mean_z=zc[f].mean(),
                             ci_low=zc[f].mean() - 1.96 * se[f], ci_high=zc[f].mean() + 1.96 * se[f]))
    return pd.DataFrame(rows)


def auc_ci(auc, n1, n0):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))
    return auc - 1.96 * se, auc + 1.96 * se


def cv_auc(Xp, yp, seed=42):
    oof = np.zeros(len(yp))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xp, yp):
        m = LGBMClassifier(n_estimators=400, **PAIR_PARAMS).fit(Xp.iloc[tr], yp[tr])
        oof[va] = m.predict_proba(Xp.iloc[va])[:, 1]
    return roc_auc_score(yp, oof)


def boundaries(X, y, global_score):
    feat_rows, model_rows = [], []
    for lo, hi in PAIRS:
        m = (y == lo) | (y == hi)
        Xp, yp = X[m].reset_index(drop=True), (y[m] == hi).astype(int)
        n1, n0 = yp.sum(), len(yp) - yp.sum()
        clf = LGBMClassifier(n_estimators=400, **PAIR_PARAMS).fit(Xp, yp)
        sv = np.abs(clf.predict_proba(Xp, pred_contrib=True)[:, :-1]).mean(axis=0)
        for i, f in enumerate(FEATURES):
            auc = roc_auc_score(yp, Xp[f])
            low, high = auc_ci(auc, n1, n0)
            feat_rows.append(dict(boundary=f"{lo}|{hi}", feature=f, auc=auc, ci_low=low, ci_high=high,
                                  significant=(low > 0.5) or (high < 0.5), shap_share_pct=100 * sv[i] / sv.sum()))
        g = roc_auc_score(yp, global_score[m])
        model_rows.append(dict(boundary=f"{lo}|{hi}", n_lower=n0, n_upper=n1,
                               auc_all=cv_auc(Xp, yp), auc_alcohol_only=cv_auc(Xp[["alcohol"]], yp),
                               auc_without_alcohol=cv_auc(Xp.drop(columns="alcohol"), yp),
                               auc_global_lgbm_reg=g, ci_global=auc_ci(g, n1, n0)))
        print(f"  boundary {lo}|{hi}: {model_rows[-1]['auc_all']:.3f} pair model, {g:.3f} global lgbm_reg")
    models = pd.DataFrame(model_rows)
    models[["global_ci_low", "global_ci_high"]] = pd.DataFrame(models.pop("ci_global").tolist())
    return pd.DataFrame(feat_rows), models


def one_vs_rest(X, y):
    from scipy import stats
    pooled = X["alcohol"][(y >= 5) & (y <= 7)]
    rows = []
    for c in np.unique(y):
        yc = (y == c).astype(int)
        auc = cv_auc(X, yc)
        low, high = auc_ci(auc, yc.sum(), len(yc) - yc.sum())
        rows.append(dict(quality=c, n=int(yc.sum()), auc_all=auc, ci_low=low, ci_high=high,
                         auc_alcohol_only=cv_auc(X[["alcohol"]], yc),
                         ks_alcohol_vs_pooled_5_7_p=stats.ks_2samp(X["alcohol"][y == c], pooled).pvalue))
        print(f"  {c} vs rest: AUC {auc:.3f}")
    return pd.DataFrame(rows)


def class_shap(X, y):
    model = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X, y)
    contrib = model.predict(X, pred_contrib=True)
    sv, base = contrib[:, :-1], contrib[0, -1]
    rows = []
    for c in np.unique(y):
        m = y == c
        row = dict(quality=c, n=int(m.sum()), base=base, mean_prediction=(sv[m].sum(1) + base).mean())
        row.update({f: sv[m, i].mean() for i, f in enumerate(FEATURES)})
        row["other 10 features"] = sv[m][:, [i for i, f in enumerate(FEATURES) if f != "alcohol"]].sum(1).mean()
        row["shortfall"] = c - row["mean_prediction"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def heat(ax, M, rows, cols, title, vmax, fmt="{:+.2f}", mark=None):
    ax.imshow(M, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = fmt.format(v) + ("*" if mark is not None and mark[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.65 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)


def plot_profile(prof, bf):
    order = list(prof[prof.quality == 8].set_index("feature")["mean_z"].abs().sort_values(ascending=False).index)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    M = prof.pivot(index="feature", columns="quality", values="mean_z").loc[order]
    n = prof.groupby("quality")["n"].first()
    heat(axes[0], M.to_numpy(), order, [f"{c}\n(n={n[c]})" for c in M.columns],
         "Mean z-score per quality class (0 = average wine)", vmax=1.0)
    A = bf.pivot(index="feature", columns="boundary", values="auc").loc[order][[f"{a}|{b}" for a, b in PAIRS]]
    S = bf.pivot(index="feature", columns="boundary", values="significant").loc[order][A.columns]
    heat(axes[1], A.to_numpy() - 0.5, order, list(A.columns),
         "Univariate AUC - 0.5 between adjacent classes (* = 95% CI excludes 0.5)", vmax=0.3,
         mark=S.to_numpy().astype(bool))
    axes[1].set_yticklabels([])
    fig.suptitle("E16: each feature, class by class (left: orange = above the average wine; right: orange = higher in the better class)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "profile_and_boundaries.png", dpi=150)
    plt.close(fig)


def plot_boundary_models(bm):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(bm))
    w = 0.2
    for k, (col, lab, c) in enumerate([("auc_alcohol_only", "pair model, alcohol only", "#84b9f3"),
                                       ("auc_without_alcohol", "pair model, without alcohol", ORANGE),
                                       ("auc_all", "pair model, all 11 features", BLUE),
                                       ("auc_global_lgbm_reg", "global lgbm_reg score", AQUA)]):
        ax.bar(x + (k - 1.5) * w, bm[col], w, label=lab, color=c)
    ax.axhline(0.5, color=INK, lw=1.5, ls="--")
    ax.set_xticks(x, [f"{b}\n(n={lo}+{hi})" for b, lo, hi in zip(bm.boundary, bm.n_lower, bm.n_upper)])
    ax.set_ylim(0.3, 0.85)
    ax.set_ylabel("5-fold CV ROC AUC")
    ax.set_title("How well can two adjacent classes be told apart?\n(dashed 0.5 = no separation; below it, "
                 "the better class is ranked lower)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncols=2)
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(FIGURES / "boundary_models.png", dpi=150)
    plt.close(fig)


def plot_class_shap(cs):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(cs))
    ax.bar(x - 0.2, cs["alcohol"], 0.38, color=BLUE, label="alcohol")
    ax.bar(x + 0.2, cs["other 10 features"], 0.38, color=ORANGE, label="other 10 features")
    ax.scatter(x, cs["quality"] - cs["base"], marker="_", s=900, color=INK, lw=2,
               label="needed to reach the true class")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, [f"{q}\n(n={n})" for q, n in zip(cs.quality, cs.n)])
    ax.set_xlabel("true quality")
    ax.set_ylabel("mean TreeSHAP (quality points)")
    ax.set_title("lgbm_reg: how far each part moves the prediction, by true class", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(FIGURES / "class_shap.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    global_score = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]

    prof = profile(X, y)
    prof.to_csv(RESULTS / "class_profile.csv", index=False, float_format="%.4f")
    print(prof.pivot(index="feature", columns="quality", values="mean_z").round(2).to_string())

    print("\nboundaries")
    bf, bm = boundaries(X, y, global_score)
    bf.to_csv(RESULTS / "class_boundary_features.csv", index=False, float_format="%.4f")
    bm.to_csv(RESULTS / "class_boundary_models.csv", index=False, float_format="%.4f")
    print(bf.pivot(index="feature", columns="boundary", values="auc").round(3).to_string())
    print(bf[bf.significant].groupby("boundary")["feature"].apply(list).to_string())
    print(bf.pivot(index="feature", columns="boundary", values="shap_share_pct").round(1).to_string())
    print(bm.round(3).to_string())

    print("\none vs rest")
    ovr = one_vs_rest(X, y)
    ovr.to_csv(RESULTS / "class_one_vs_rest.csv", index=False, float_format="%.4g")
    print(ovr.round(3).to_string())
    bands = pd.crosstab(y, np.floor(X["alcohol"]).clip(9, 13).astype(int), normalize="index") * 100
    bands.index.name, bands.columns.name = "quality", "alcohol band (9 = below 10%, 13 = 13% or more)"
    bands.to_csv(RESULTS / "class_alcohol_bands.csv", float_format="%.2f")

    cs = class_shap(X, y)
    cs.to_csv(RESULTS / "class_shap.csv", index=False, float_format="%.4f")
    print(cs.set_index("quality").round(3).T.to_string())

    plot_profile(prof, bf)
    plot_boundary_models(bm)
    plot_class_shap(cs)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
