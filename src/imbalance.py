"""E17: does correcting the class imbalance help?

Class counts are 87 / 459 / 6307 / 6059 / 1884 / 204 for quality 3-8, so 82% of the wines are 5 or 6. Every method
below is a common fix for imbalance. Each is run with the base 5-fold CV and scored with the nested CV of E13
(cut points fitted on 4/5 of the OOF rows, outer seed 2026), with 3 LightGBM seeds.

    reg                 lgbm_reg, the baseline (LGBM_BASE, 800 trees, regression on the label)
    reg_w_sqrt          sample weights (n_max / n_class) ** 0.5
    reg_w_balanced      sample weights n / (6 * n_class) (each class carries the same total weight)
    reg_smote           SMOTE: every class oversampled to the majority size with synthetic wines interpolated
                        between a wine and one of its 5 nearest same-class neighbours (training folds only)
    clf                 LightGBM multiclass, expected class + cut points (lgbm_clf)
    clf_balanced        the same with class_weight="balanced"
    ordinal_fh          Frank & Hall ordinal decomposition: one binary LightGBM per cut P(y > k), k = 3..7;
                        score = 3 + sum_k P(y > k). Each binary task is less imbalanced than the 6-class task.
    ordinal_fh_balanced the same with every binary task reweighted to 50/50 (is_unbalance)
    clf_argmax / clf_balanced_argmax   the most likely class, no cut points (the usual classifier decision)
    reg_cuts_balanced_acc              the reg scores, with cut points fitted to maximise balanced accuracy
                                       instead of QWK

Metrics: QWK (the competition metric, mean over outer folds); balanced accuracy (mean recall of the 6 classes),
macro F1, accuracy, recall and precision of the rare classes 3-4 (merged) and 8, and the share of predictions within one class of
the truth. All but QWK are pooled over the outer held-out rows (every wine is scored once).

Writes results/imbalance.csv (per seed), imbalance_summary.csv, imbalance_recall.csv, figures/imbalance/*.png.
Usage:  python src/imbalance.py        (about 4 minutes on 28 cores)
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
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "imbalance"
SEEDS = [42, 0, 1]
BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#e7e7e7"


# ---------------------------------------------------------------- resampling / weights
def class_weights(y, power):
    labels, counts = np.unique(y, return_counts=True)
    if power == "balanced":
        w = len(y) / (len(labels) * counts)
    else:
        w = (counts.max() / counts) ** power
    return pd.Series(w, index=labels)[y].to_numpy()


def smote(X, y, rng, k=5):
    """Oversample every class to the majority size by interpolating between same-class nearest neighbours."""
    Xs = X.to_numpy(float)
    scale = Xs.std(axis=0)
    labels, counts = np.unique(y, return_counts=True)
    new_X, new_y = [Xs], [y]
    for c, n in zip(labels, counts):
        need = counts.max() - n
        if need == 0:
            continue
        Xc = Xs[y == c]
        nn = NearestNeighbors(n_neighbors=min(k, n - 1) + 1).fit(Xc / scale)
        neigh = nn.kneighbors(Xc / scale, return_distance=False)[:, 1:]
        i = rng.integers(0, n, need)
        j = neigh[i, rng.integers(0, neigh.shape[1], need)]
        new_X.append(Xc[i] + rng.random((need, 1)) * (Xc[j] - Xc[i]))
        new_y.append(np.full(need, c))
    return pd.DataFrame(np.vstack(new_X), columns=X.columns), np.concatenate(new_y)


# ---------------------------------------------------------------- base CV scores
def cv_scores(X, y, labels, variant, seed):
    """OOF score (continuous) and, for classifiers, OOF probabilities."""
    params = dict(LGBM_BASE, random_state=seed)
    score, proba = np.zeros(len(y)), np.zeros((len(y), len(labels)))
    rng = np.random.default_rng(seed)
    for tr, va in folds(y):
        Xtr, ytr, Xva = X.iloc[tr], y[tr], X.iloc[va]
        if variant.startswith("reg"):
            w = None
            if variant == "reg_w_sqrt":
                w = class_weights(ytr, 0.5)
            elif variant == "reg_w_balanced":
                w = class_weights(ytr, "balanced")
            elif variant == "reg_smote":
                Xtr, ytr = smote(Xtr, ytr, rng)
            m = LGBMRegressor(n_estimators=800, **params).fit(Xtr, ytr, sample_weight=w)
            score[va] = m.predict(Xva)
        elif variant.startswith("clf"):
            cw = "balanced" if "balanced" in variant else None
            m = LGBMClassifier(n_estimators=600, class_weight=cw, **params).fit(Xtr, np.searchsorted(labels, ytr))
            proba[va] = m.predict_proba(Xva)
            score[va] = proba[va] @ labels
        elif variant.startswith("ordinal_fh"):
            p_gt = []
            for k in labels[:-1]:
                m = LGBMClassifier(n_estimators=600, is_unbalance="balanced" in variant, **params)
                p_gt.append(m.fit(Xtr, (ytr > k).astype(int)).predict_proba(Xva)[:, 1])
            score[va] = labels[0] + np.sum(p_gt, axis=0)
    return score, proba


# ---------------------------------------------------------------- cut points for another objective
def fit_thresholds_balanced(y_true, pred, labels):
    """Cut points that maximise balanced accuracy (mean per-class recall), same search as fit_thresholds."""
    labels = np.asarray(sorted(labels))
    k = len(labels)
    y_codes = np.searchsorted(labels, y_true)
    n_per = np.bincount(y_codes, minlength=k)

    def loss(t):
        p = np.searchsorted(np.sort(t), pred)
        return -np.mean(np.bincount(y_codes[p == y_codes], minlength=k) / n_per)

    best = np.quantile(pred, np.arange(1, k) / k)  # equal-size classes as the start
    for _ in range(5):
        res = minimize(loss, best, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-5, "fatol": 1e-7})
        if res.fun >= loss(best) - 1e-9:
            break
        best = res.x
    return np.sort(best)


def evaluate(y, labels, outer, score=None, proba=None, cut_fn=fit_thresholds):
    """Nested-CV predictions: every outer held-out row predicted once. Returns per-fold QWK and pooled preds."""
    pred, fold_qwk = np.zeros(len(y), int), []
    for tr, va in outer:
        if proba is not None:  # argmax decision, no cut points
            pred[va] = labels[proba[va].argmax(1)]
        else:
            pred[va] = apply_thresholds(score[va], cut_fn(y[tr], score[tr], labels), labels)
        fold_qwk.append(qwk(y[va], pred[va]))
    return np.array(fold_qwk), pred


def metrics(y, pred, fold_qwk):
    rare = np.isin(y, [3, 4])
    return dict(qwk=fold_qwk.mean(), balanced_acc=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"), accuracy=(pred == y).mean(),
                recall_3_4=np.isin(pred[rare], [3, 4]).mean(), recall_8=(pred[y == 8] == 8).mean(),
                # precision of the rare predictions; the base rates are 3.6% (3-4) and 1.4% (8), so a value near
                # those means the wines flagged as rare are picked at random
                precision_3_4=np.isin(y[np.isin(pred, [3, 4])], [3, 4]).mean() if np.isin(pred, [3, 4]).any()
                else np.nan,
                precision_8=(y[pred == 8] == 8).mean() if (pred == 8).any() else np.nan,
                within_one=(np.abs(pred - y) <= 1).mean(), n_pred_3_4=int(np.isin(pred, [3, 4]).sum()),
                n_pred_8=int((pred == 8).sum()))


def plot(summary, recall):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    for v, r in summary.iterrows():
        if "argmax" in v or "cuts" in v:
            c = AQUA
        elif "balanced" in v or "w_sqrt" in v or "smote" in v:
            c = ORANGE
        else:
            c = BLUE
        ax.scatter(r["balanced_acc"], r["qwk"], s=60, color=c, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(v, (r["balanced_acc"], r["qwk"]), textcoords="offset points",
                    xytext=(6, -11) if v in ("reg_smote", "reg_cuts_balanced_acc") else (6, 3), fontsize=7.5)
    ax.set_xlabel("balanced accuracy (mean recall of the 6 classes)")
    ax.set_ylabel("QWK (nested CV, mean of 3 seeds)")
    ax.set_title("QWK vs balanced accuracy\n(blue = unweighted model, orange = reweighting / resampling, "
                 "aqua = other decision rule)", fontsize=9.5)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    M = recall.to_numpy() * 100
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 55 else INK)
    ax.set_xticks(range(M.shape[1]), [f"{c}" for c in recall.columns])
    ax.set_yticks(range(M.shape[0]), recall.index, fontsize=8)
    ax.set_xlabel("true quality")
    ax.set_title("Recall per class (%), seed 42", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("E17: every rebalancing method lowers QWK, and none raises balanced accuracy", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "tradeoff.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    base_variants = ["reg", "reg_w_sqrt", "reg_w_balanced", "reg_smote", "clf", "clf_balanced",
                     "ordinal_fh", "ordinal_fh_balanced"]
    rows, recall_rows = [], {}
    for seed in SEEDS:
        for v in base_variants:
            score, proba = cv_scores(X, y, labels, v, seed)
            runs = [(v, evaluate(y, labels, outer, score=score))]
            if v.startswith("clf"):
                runs.append((f"{v}_argmax", evaluate(y, labels, outer, proba=proba)))
            if v == "reg":
                runs.append(("reg_cuts_balanced_acc",
                             evaluate(y, labels, outer, score=score, cut_fn=fit_thresholds_balanced)))
            for name, (fq, pred) in runs:
                rows.append(dict(variant=name, seed=seed, **metrics(y, pred, fq),
                                 **{f"fold{i}": q for i, q in enumerate(fq)}))
                if seed == SEEDS[0]:
                    recall_rows[name] = [(pred[y == c] == c).mean() for c in labels]
            print(f"  seed {seed} {v:20s} QWK {rows[-len(runs)]['qwk']:.4f}  ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    ref = res[res.variant == "reg"].set_index("seed")["qwk"]
    res["qwk_vs_reg"] = res["qwk"] - res["seed"].map(ref)
    res.to_csv(RESULTS / "imbalance.csv", index=False, float_format="%.5f")
    cols = ["qwk", "qwk_vs_reg", "balanced_acc", "macro_f1", "accuracy", "recall_3_4", "precision_3_4", "recall_8",
            "precision_8", "within_one",
            "n_pred_3_4", "n_pred_8"]
    summary = res.groupby("variant", sort=False)[cols].mean()
    summary["qwk_sd"] = res.groupby("variant", sort=False)["qwk"].std()
    summary["seeds_better_than_reg"] = res.assign(b=res.qwk_vs_reg > 0).groupby("variant", sort=False)["b"].sum()
    summary.to_csv(RESULTS / "imbalance_summary.csv", float_format="%.4f")
    recall = pd.DataFrame(recall_rows, index=labels).T
    recall.to_csv(RESULTS / "imbalance_recall.csv", float_format="%.4f")
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string())
    print((recall * 100).round(1).to_string())
    plot(summary, recall)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
