"""E37: one small tree per feature, then one tree on their outputs (stacked trees).

Level 1: for each of the 11 features, a DecisionTreeRegressor on that feature alone (depth 3, min leaf 100, the E34
setting). Each turns its feature into a predicted quality (a step function of the feature). Out-of-fold predictions
come from the base folds every other model uses (common.folds, seed 42); test predictions from the tree fitted on all
of train.

Level 2: one DecisionTreeRegressor on the 11 level-1 scores. Scored like the ensembles (ensemble.py): outer
StratifiedKFold(5, seed 2026) over the OOF rows; in each outer training set the meta tree's depth (2-6) and min leaf
(50-400) are chosen by 4-fold inner OOF QWK, and its QWK cut points are fitted on those inner OOF scores.

Compared on the same outer folds:
    meta linear     linear regression on the 11 level-1 scores (additive: a weighted sum of 11 step functions)
    alcohol tree    the level-1 alcohol score alone (= the E34 depth-3 alcohol tree), cut points only
    lgbm_reg        oof/lgbm_reg.npz, cut points only (the ensemble.py `single:lgbm_reg` protocol)

Usage:  .venv/Scripts/python src/feature_trees.py [--overwrite]
Writes results/feature_trees_{level1,cv,summary,meta_leaves}.csv, figures/feature_trees_level1.png,
figures/feature_trees_meta.png and submissions/feature_trees.csv.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import ParameterGrid, StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeRegressor, plot_tree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import OOF_DIR  # noqa: E402
from common import (FEATURES, ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, folds,  # noqa: E402
                    load_data, qwk, write_submission)

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
LEVEL1 = dict(max_depth=3, min_samples_leaf=100, random_state=42)
META_GRID = list(ParameterGrid({"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [50, 100, 200, 400]}))
BLUE, BLUE_DARK, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#191919", "#666666", "#e7e7e7"
SHORT = {"fixed acidity": "fixed_acid", "volatile acidity": "volatile_acid", "citric acid": "citric",
         "residual sugar": "sugar", "chlorides": "chlorides", "free sulfur dioxide": "free_SO2",
         "total sulfur dioxide": "total_SO2", "density": "density", "pH": "pH", "sulphates": "sulphates",
         "alcohol": "alcohol"}


def level1(train, test):
    """OOF and test step-function scores, one column per feature (named f'{short}_score')."""
    y = train[TARGET].to_numpy()
    Z, Zt = pd.DataFrame(index=train.index), pd.DataFrame(index=test.index)
    for f in FEATURES:
        col = f"{SHORT[f]}_score"
        Z[col] = 0.0
        for tr, va in folds(y):
            m = DecisionTreeRegressor(**LEVEL1).fit(train[[f]].iloc[tr], y[tr])
            Z.iloc[va, Z.columns.get_loc(col)] = m.predict(train[[f]].iloc[va])
        Zt[col] = DecisionTreeRegressor(**LEVEL1).fit(train[[f]], y).predict(test[[f]])
    return Z, Zt


def inner_oof(Z, y, factory, seed):
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(4, shuffle=True, random_state=seed).split(Z, y):
        s[va] = factory().fit(Z.iloc[tr], y[tr]).predict(Z.iloc[va])
    return s


def select_meta(Z, y, labels, seed):
    best = None
    for p in META_GRID:
        f = (lambda p=p: DecisionTreeRegressor(**p, random_state=42))
        s = inner_oof(Z, y, f, seed)
        thr = fit_thresholds(y, s, labels)
        key = (qwk(y, apply_thresholds(s, thr, labels)), -p["max_depth"], p["min_samples_leaf"])
        if best is None or key > best[0]:
            best = (key, p, thr)
    return best[1], best[2]


def plot_level1(train, Z, l1q, path):
    y = train[TARGET].to_numpy()
    order = l1q.sort_values("qwk_alone", ascending=False).feature.tolist()
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2), sharey=True)
    for ax, f in zip(axes.ravel(), order):
        x = train[f].to_numpy()
        m = DecisionTreeRegressor(**LEVEL1).fit(train[[f]], y)
        lo, hi = np.quantile(x, [0.005, 0.995])
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        cx = [x[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        cy = [y[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        ax.scatter(cx, cy, s=14, color=BLUE, alpha=0.5, linewidths=0)
        xs = np.linspace(lo, hi, 800)
        ax.step(xs, m.predict(pd.DataFrame({f: xs})), where="post", color=BLUE_DARK, linewidth=2)
        q = l1q.set_index("feature").loc[f, "qwk_alone"]
        ax.set_title(f"{f}  (QWK alone {q:.3f})", loc="left", fontsize=9.5, color=TEXT)
        ax.set_xlim(lo, hi)
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes.ravel()[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("quality")
    fig.suptitle("Level 1: one depth-3 tree per feature (line) over the mean quality in 20 quantile bins (dots)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/feature_trees.csv")
    args = ap.parse_args()
    train, test = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    Z, Zt = level1(train, test)
    # each level-1 score alone, with cut points fitted on the same OOF rows (optimistic, for ranking only)
    l1q = pd.DataFrame([dict(feature=f, qwk_alone=qwk(y, apply_thresholds(
        Z[f"{SHORT[f]}_score"], fit_thresholds(y, Z[f"{SHORT[f]}_score"].to_numpy(), labels), labels)),
        score_sd=Z[f"{SHORT[f]}_score"].std(), corr_with_alcohol_score=np.corrcoef(
            Z[f"{SHORT[f]}_score"], Z["alcohol_score"])[0, 1]) for f in FEATURES])
    l1q = l1q.sort_values("qwk_alone", ascending=False)
    l1q.to_csv(RESULTS / "feature_trees_level1.csv", index=False, float_format="%.4f")
    print("level 1, each single-feature tree alone (OOF, cut points fitted on the same rows):")
    print(l1q.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lgbm = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]
    methods = ["meta tree", "meta linear", "alcohol tree", "lgbm_reg"]
    preds = {m: np.zeros(len(y), dtype=int) for m in methods}
    rows = []
    outer = StratifiedKFold(5, shuffle=True, random_state=2026).split(Z, y)
    for k, (tr, va) in enumerate(outer, start=1):
        Ztr = Z.iloc[tr].reset_index(drop=True)
        params, thr = select_meta(Ztr, y[tr], labels, 2026 + k)
        m = DecisionTreeRegressor(**params, random_state=42).fit(Ztr, y[tr])
        preds["meta tree"][va] = apply_thresholds(m.predict(Z.iloc[va]), thr, labels)
        thr = fit_thresholds(y[tr], inner_oof(Ztr, y[tr], LinearRegression, 2026 + k), labels)
        lin = LinearRegression().fit(Ztr, y[tr])
        preds["meta linear"][va] = apply_thresholds(lin.predict(Z.iloc[va]), thr, labels)
        for name, s in [("alcohol tree", Z["alcohol_score"].to_numpy()), ("lgbm_reg", lgbm)]:
            preds[name][va] = apply_thresholds(s[va], fit_thresholds(y[tr], s[tr], labels), labels)
        row = dict(fold=k, meta_depth=params["max_depth"], meta_min_leaf=params["min_samples_leaf"],
                   meta_leaves=m.get_n_leaves(), **{n: qwk(y[va], preds[n][va]) for n in methods})
        rows.append(row)
        print(f"fold {k}: " + ", ".join(f"{n} {row[n]:.4f}" for n in methods)
              + f"  (meta depth {params['max_depth']}, leaf {params['min_samples_leaf']}, {m.get_n_leaves()} leaves)")
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "feature_trees_cv.csv", index=False, float_format="%.6f")
    summ = pd.DataFrame([dict(method=n, qwk_mean=cv[n].mean(), qwk_sd=cv[n].std(ddof=0),
                              minus_lgbm_reg=(cv[n] - cv["lgbm_reg"]).mean(),
                              minus_lgbm_reg_sd=(cv[n] - cv["lgbm_reg"]).std(ddof=0),
                              folds_better_than_lgbm_reg=int((cv[n] > cv["lgbm_reg"]).sum()),
                              minus_alcohol_tree=(cv[n] - cv["alcohol tree"]).mean(),
                              folds_better_than_alcohol_tree=int((cv[n] > cv["alcohol tree"]).sum()),
                              predicts=" ".join(map(str, np.unique(preds[n])))) for n in methods])
    summ.to_csv(RESULTS / "feature_trees_summary.csv", index=False, float_format="%.6f")
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lin = LinearRegression().fit(Z, y)
    coef = pd.Series(lin.coef_, index=Z.columns).sort_values(key=np.abs, ascending=False)
    print("\nmeta linear coefficients (per point of each level-1 score), all OOF rows:")
    print(coef.round(3).to_string())

    # final meta tree: tuned by inner OOF on all rows, refitted on all OOF rows
    params, thr = select_meta(Z, y, labels, 42)
    meta = DecisionTreeRegressor(**params, random_state=42).fit(Z, y)
    used = pd.Series(meta.feature_importances_, index=Z.columns).sort_values(ascending=False)
    print(f"\nfinal meta tree {params}: {meta.get_n_leaves()} leaves; cut points {np.round(thr, 3)}")
    print("share of the meta tree's impurity reduction per level-1 score:")
    print((100 * used[used > 0]).round(1).to_string())
    leaf = meta.apply(Z)
    lv = pd.DataFrame(dict(leaf=leaf, y=y)).groupby("leaf").y.agg(["size", "mean"]).reset_index()
    lv["predicted_class"] = apply_thresholds(lv["mean"].to_numpy(), thr, labels)
    lv.to_csv(RESULTS / "feature_trees_meta_leaves.csv", index=False, float_format="%.4f")

    test_pred = apply_thresholds(meta.predict(Zt), thr, labels)
    if (SUBMISSIONS / "feature_trees.csv").exists() and not args.overwrite:
        print("submissions/feature_trees.csv exists, not overwriting (use --overwrite)")
    else:
        write_submission(test[ID], test_pred, "feature_trees")
        print(f"wrote submissions/feature_trees.csv; test class counts "
              f"{pd.Series(test_pred).value_counts().sort_index().to_dict()}")

    plot_level1(train, Z, l1q, FIGURES / "feature_trees_level1.png")
    fig, ax = plt.subplots(figsize=(max(12, meta.get_n_leaves() * 1.5), max(5, meta.get_depth() * 2.1)))
    nodes = [n for n in plot_tree(meta, feature_names=list(Z.columns), filled=True, rounded=True, impurity=False,
                                  precision=2, fontsize=8, ax=ax) if "samples =" in n.get_text()]
    colours = {3: "#a8262a", 4: "#e0534d", 5: "#f29d92", 6: "#84b9f3", 7: "#257de0", 8: "#0e3d7e"}
    t_ = meta.tree_
    for i, n in enumerate(nodes):
        if t_.children_left[i] == -1:
            c = int(apply_thresholds(t_.value[i].ravel(), thr, labels)[0])
            n.set_text(n.get_text() + f"\n-> predict {c}")
            n.set_bbox(dict(boxstyle="round", facecolor=colours[c], edgecolor="black"))
            n.set_fontweight("bold")
            if c in (3, 4, 7, 8):
                n.set_color("white")
    ax.set_title("Level 2: the meta tree over the 11 single-feature scores (each score = that feature's tree "
                 "prediction, in quality points)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_trees_meta.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
