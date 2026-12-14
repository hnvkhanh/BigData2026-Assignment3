"""E34: a decision-tree regressor on alcohol alone.

A tree on one feature is a step function: each leaf is an alcohol interval with its mean quality, and the QWK cut
points turn each interval into a class. This asks how much of the E26 single tree (all 11 features) and of LightGBM
is left once the model can only see alcohol.

Protocol as in E26 (src/single_tree_regressor.py): nested 5-fold CV (outer StratifiedKFold seed 2026). In each outer
training set the tree's max depth and min leaf size are chosen on 4-fold inner OOF QWK, with cut points fitted on
those inner OOF scores. The same outer/inner splits and cut-point procedure are used for the paired baselines:
    tree_all    the E26 tree on all 11 features (E26 grid)
    lgbm_alc    LightGBM regression (LGBM_BASE, 800 trees) on alcohol only
    lgbm_all    LightGBM regression on all 11 features (lgbm_reg)

The final tree is chosen by 5-fold OOF tuning on all of train and refitted on all of train.

Usage:  .venv/Scripts/python src/alcohol_tree.py [--overwrite]
Writes results/alcohol_tree_{cv,summary,leaves,confusion_counts}.csv, figures/alcohol_tree.png (the step function
over the training data) and figures/alcohol_tree_diagram.png, and submissions/alcohol_tree.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import ParameterGrid, StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeRegressor, plot_tree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, load_data,  # noqa: E402
                    qwk, write_submission)

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
SEED, OUTER_SEED, OUTER_SPLITS, INNER_SPLITS = 42, 2026, 5, 4
ALC_GRID = list(ParameterGrid({"max_depth": [1, 2, 3, 4, 5, 6], "min_samples_leaf": [50, 100, 200, 400]}))
ALL_GRID = list(ParameterGrid({"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [50, 100, 200]}))  # E26
BLUE, BLUE_DARK, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#191919", "#666666", "#e7e7e7"


def inner_oof(X, y, factory, seed):
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(X, y):
        s[va] = factory().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return s


def select_tree(X, y, labels, seed, grid):
    """Best (qwk, params, thresholds) by inner OOF QWK; ties go to the shallower tree with larger leaves."""
    best = None
    for params in grid:
        s = inner_oof(X, y, lambda p=params: DecisionTreeRegressor(**p, random_state=SEED), seed)
        thr = fit_thresholds(y, s, labels)
        key = (qwk(y, apply_thresholds(s, thr, labels)), -params["max_depth"], params["min_samples_leaf"])
        if best is None or key > best[0]:
            best = (key, params, thr)
    return best[0][0], best[1], best[2]


def leaf_table(model, X, y, thr, labels):
    """One row per leaf, in alcohol order: interval, wines, mean quality, class, and the class mix inside it."""
    leaf = model.apply(X)
    rows = []
    for node in np.unique(leaf):
        a = X["alcohol"].to_numpy()[leaf == node]
        yy = y[leaf == node]
        mean = float(model.tree_.value[node].ravel()[0])
        rows.append(dict(alcohol_from=a.min(), alcohol_to=a.max(), wines=len(yy), mean_quality=mean,
                         predicted_class=int(apply_thresholds(np.array([mean]), thr, labels)[0]),
                         **{f"share_{c}": (yy == c).mean() for c in labels}))
    t = pd.DataFrame(rows).sort_values("alcohol_from").reset_index(drop=True)
    # cut between neighbouring leaves = the split threshold, i.e. the midpoint the tree learned
    tree_ = model.tree_
    cuts = np.sort(tree_.threshold[tree_.children_left != -1])
    t["lower_cut"] = np.r_[-np.inf, cuts]
    t["upper_cut"] = np.r_[cuts, np.inf]
    t.insert(0, "leaf", np.arange(1, len(t) + 1))
    return t


def plot_steps(model, leaves, train, thr, labels, path):
    a, y = train["alcohol"].to_numpy(), train[TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    # raw mean quality per 0.1% alcohol bin (bins with at least 30 wines), as the reference
    b = np.round(a, 1)
    g = pd.DataFrame(dict(b=b, y=y)).groupby("b").y.agg(["mean", "size"])
    g = g[g["size"] >= 30]
    ax.scatter(g.index, g["mean"], s=np.clip(g["size"] / 15, 6, 80), color=BLUE, alpha=0.45, linewidths=0,
               label="mean quality per 0.1% alcohol (size = wines)")
    xs = np.linspace(a.min(), a.max(), 2000)
    ax.step(xs, model.predict(pd.DataFrame({"alcohol": xs})), where="post", color=BLUE_DARK, linewidth=2.2,
            label="tree prediction")
    for t, (lo, hi) in zip(thr, zip(labels[:-1], labels[1:])):
        if 5.0 <= t <= 7.0:
            ax.axhline(t, color=TEXT_2, linewidth=0.8, linestyle="--")
            ax.text(a.max(), t, f" {lo}|{hi}", va="center", fontsize=8, color=TEXT_2)
    for _, r in leaves.iterrows():
        mid = (max(r.alcohol_from, a.min()) + min(r.alcohol_to, a.max())) / 2
        ax.text(mid, r.mean_quality + 0.04, f"{int(r.wines):,}\n-> {int(r.predicted_class)}", ha="center",
                va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xlabel("alcohol (%)")
    ax.set_ylabel("quality")
    ax.set_ylim(4.9, 7.1)
    ax.set_title(f"Decision tree on alcohol only: {model.get_n_leaves()} leaves (labels: wines -> class; "
                 "dashed = QWK cut points)", loc="left", fontsize=10.5, color=TEXT)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_diagram(model, thr, labels, path):
    fig, ax = plt.subplots(figsize=(max(10, model.get_n_leaves() * 1.6), max(5, model.get_depth() * 2.0)))
    nodes = [n for n in plot_tree(model, feature_names=["alcohol"], filled=True, rounded=True, impurity=False,
                                  precision=2, fontsize=9, ax=ax) if "samples =" in n.get_text()]
    tree_ = model.tree_
    colours = {3: "#d73027", 4: "#fc8d59", 5: "#fee090", 6: "#e0f3f8", 7: "#91bfdb", 8: "#4575b4"}
    for i, n in enumerate(nodes):
        if tree_.children_left[i] == -1:
            c = int(apply_thresholds(tree_.value[i].ravel(), thr, labels)[0])
            n.set_text(n.get_text() + f"\n-> predict {c}")
            n.set_bbox(dict(boxstyle="round", facecolor=colours[c], edgecolor="black"))
            n.set_fontweight("bold")
    ax.set_title("Decision tree on alcohol only (value = mean quality in the node)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/alcohol_tree.csv")
    args = ap.parse_args()
    t0 = time.time()
    train, test = load_data()
    X_all, y = train[FEATURES], train[TARGET].to_numpy()
    X_alc = train[["alcohol"]]
    labels = np.sort(np.unique(y))
    methods = ["tree_alc", "tree_all", "lgbm_alc", "lgbm_all"]
    preds = {m: np.zeros(len(y), dtype=int) for m in methods}
    rows = []

    outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED).split(X_all, y)
    for fold, (tr, va) in enumerate(outer, start=1):
        seed = OUTER_SEED + fold
        row = dict(fold=fold)
        for name, X, grid in [("tree_alc", X_alc, ALC_GRID), ("tree_all", X_all, ALL_GRID)]:
            Xtr = X.iloc[tr].reset_index(drop=True)
            _, params, thr = select_tree(Xtr, y[tr], labels, seed, grid)
            m = DecisionTreeRegressor(**params, random_state=SEED).fit(Xtr, y[tr])
            preds[name][va] = apply_thresholds(m.predict(X.iloc[va]), thr, labels)
            row |= {f"{name}_depth": params["max_depth"], f"{name}_min_leaf": params["min_samples_leaf"],
                    f"{name}_leaves": m.get_n_leaves()}
        for name, X in [("lgbm_alc", X_alc), ("lgbm_all", X_all)]:
            Xtr = X.iloc[tr].reset_index(drop=True)
            s = inner_oof(Xtr, y[tr], lambda: LGBMRegressor(n_estimators=800, **LGBM_BASE), seed)
            thr = fit_thresholds(y[tr], s, labels)
            m = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(Xtr, y[tr])
            preds[name][va] = apply_thresholds(m.predict(X.iloc[va]), thr, labels)
        for name in methods:
            row[f"{name}_qwk"] = qwk(y[va], preds[name][va])
        rows.append(row)
        print(f"fold {fold}: " + ", ".join(f"{n} {row[f'{n}_qwk']:.4f}" for n in methods)
              + f"  (alcohol tree depth {row['tree_alc_depth']}, leaf {row['tree_alc_min_leaf']}, "
              f"{row['tree_alc_leaves']} leaves)", flush=True)

    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "alcohol_tree_cv.csv", index=False, float_format="%.6f")
    summ = []
    for name in methods:
        q = cv[f"{name}_qwk"]
        d = q - cv["tree_alc_qwk"]
        summ.append(dict(method=name, qwk_mean=q.mean(), qwk_sd=q.std(ddof=0),
                         minus_tree_alc=d.mean(), minus_tree_alc_sd=d.std(ddof=0),
                         folds_better_than_tree_alc=int((d > 0).sum()),
                         pooled_accuracy=accuracy_score(y, preds[name]),
                         predicts_classes=" ".join(map(str, np.unique(preds[name])))))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_tree_summary.csv", index=False, float_format="%.6f")
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cm = pd.DataFrame(confusion_matrix(y, preds["tree_alc"], labels=labels), index=labels, columns=labels)
    cm.index.name, cm.columns.name = "actual_quality", "predicted_quality"
    cm.to_csv(RESULTS / "alcohol_tree_confusion_counts.csv")
    print("\nalcohol tree, nested-CV confusion counts:\n" + cm.to_string())

    # final tree: tuned by 5-fold OOF on all of train, refitted on all of train
    sel_qwk, params, thr = select_tree(X_alc, y, labels, SEED, ALC_GRID)
    model = DecisionTreeRegressor(**params, random_state=SEED).fit(X_alc, y)
    leaves = leaf_table(model, X_alc, y, thr, labels)
    leaves.to_csv(RESULTS / "alcohol_tree_leaves.csv", index=False, float_format="%.4f")
    print(f"\nfinal tree {params}: {model.get_n_leaves()} leaves, OOF QWK {sel_qwk:.4f} (optimistic)")
    print("cut points:", np.round(thr, 3))
    print(leaves[["leaf", "lower_cut", "upper_cut", "wines", "mean_quality", "predicted_class"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    test_pred = apply_thresholds(model.predict(test[["alcohol"]]), thr, labels)
    if (SUBMISSIONS / "alcohol_tree.csv").exists() and not args.overwrite:
        print("\nsubmissions/alcohol_tree.csv exists, not overwriting (use --overwrite)")
    else:
        write_submission(test[ID], test_pred, "alcohol_tree")
        print(f"\nwrote submissions/alcohol_tree.csv; test class counts "
              f"{pd.Series(test_pred).value_counts().sort_index().to_dict()}")

    FIGURES.mkdir(exist_ok=True)
    plot_steps(model, leaves, train, thr, labels, FIGURES / "alcohol_tree.png")
    plot_diagram(model, thr, labels, FIGURES / "alcohol_tree_diagram.png")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
