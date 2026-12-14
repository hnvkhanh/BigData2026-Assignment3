"""E39: class rebalancing with alcohol as the only feature.

E17 tried every common imbalance fix on LightGBM with all 11 features; all of them lowered QWK. This repeats the
main fixes on the alcohol-only models of E34/E38, where the picture is simplest: one feature, a handful of leaves.

Base models (alcohol only):
    tree       DecisionTreeRegressor(max_depth=3, min_samples_leaf=100) = E34
    isotonic   E38 Iso(bin=0.2, cap=12.65): isotonic regression with a flat mean above 12.65 %
    tree_clf   DecisionTreeClassifier(max_depth=3, min_samples_leaf=100), score = expected class

Rebalancing variants:
    none            no weights (baseline)
    w_sqrt          sample weights (n_max / n_class) ** 0.5
    w_balanced      sample weights n / (6 * n_class): every class carries the same total weight
    smote           every class oversampled to the majority size; with one feature SMOTE is interpolation between a
                    wine's alcohol and one of its 5 nearest same-class neighbours (training folds only)
    argmax          tree_clf only: most likely class, no cut points (with and without balanced class weights)
    cuts_bal_acc    the unweighted score with cut points fitted for balanced accuracy instead of QWK

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; in each outer training set the cut points
are fitted on 4-fold inner OOF scores (inner seed = seed * 10 + fold), the model is refitted on the outer training
set and predicts the held-out fold. QWK is the mean over the 15 folds; the other metrics are pooled over the held-out
rows of each outer seed (every wine scored once), then averaged over the 3 seeds.

Usage:  .venv/Scripts/python src/alcohol_imbalance.py      (about 1 minute)
Writes results/alcohol_imbalance_{folds,summary,leaves}.csv and figures/alcohol_imbalance.png.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from common import ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402
from imbalance import class_weights, fit_thresholds_balanced, metrics, smote  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
OUTER_SEEDS = (2026, 2027, 2028)
BLUE, GREY, TEXT, GRID = "#257de0", "#999999", "#191919", "#e7e7e7"

# (name, base model, rebalancing, decision)
VARIANTS = [
    ("tree", "tree", "none", "qwk_cuts"),
    ("tree_w_sqrt", "tree", "w_sqrt", "qwk_cuts"),
    ("tree_w_balanced", "tree", "w_balanced", "qwk_cuts"),
    ("tree_smote", "tree", "smote", "qwk_cuts"),
    ("tree_cuts_bal_acc", "tree", "none", "bal_acc_cuts"),
    ("isotonic", "isotonic", "none", "qwk_cuts"),
    ("isotonic_w_sqrt", "isotonic", "w_sqrt", "qwk_cuts"),
    ("isotonic_w_balanced", "isotonic", "w_balanced", "qwk_cuts"),
    ("isotonic_smote", "isotonic", "smote", "qwk_cuts"),
    ("tree_clf", "tree_clf", "none", "qwk_cuts"),
    ("tree_clf_balanced", "tree_clf", "w_balanced", "qwk_cuts"),
    ("tree_clf_argmax", "tree_clf", "none", "argmax"),
    ("tree_clf_balanced_argmax", "tree_clf", "w_balanced", "argmax"),
]


class Model:
    """Fit one alcohol-only base model with a rebalancing scheme; predict a score (or a class for argmax)."""

    def __init__(self, base, rebalance, seed):
        self.base, self.rebalance, self.seed = base, rebalance, seed

    def fit(self, X, y):
        w = None
        if self.rebalance == "w_sqrt":
            w = class_weights(y, 0.5)
        elif self.rebalance == "w_balanced":
            w = class_weights(y, "balanced")
        elif self.rebalance == "smote":
            X, y = smote(X, y, np.random.default_rng(self.seed))
        if self.base == "tree":
            self.m = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)
        elif self.base == "tree_clf":
            self.m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42)
        else:
            self.m = Iso(bin=0.2, cap=12.65)
        if self.base == "isotonic" and w is not None:
            self._fit_iso_weighted(X, y, w)
        else:
            self.m.fit(X, y, sample_weight=w) if self.base != "isotonic" else self.m.fit(X, y)
        return self

    def _fit_iso_weighted(self, X, y, w):
        # Iso has no sample_weight: repeat its fit with weights passed to IsotonicRegression and the cap mean
        m = self.m
        a, x = np.ravel(X["alcohol"]).astype(float), m._x(X)
        low = a <= m.cap
        from sklearn.isotonic import IsotonicRegression
        m.iso_ = IsotonicRegression(out_of_bounds="clip").fit(x[low], y[low], sample_weight=w[low])
        m.top_ = float(np.average(y[~low], weights=w[~low]))

    def score(self, X):
        if self.base == "tree_clf":
            return self.m.predict_proba(X) @ self.m.classes_
        return self.m.predict(X)

    def argmax(self, X):
        return self.m.predict(X)


def run_fold(name, base, rebalance, decision, X, y, tr, va, labels, seed):
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    full = Model(base, rebalance, seed).fit(Xtr, ytr)
    if decision == "argmax":
        return full.argmax(X.iloc[va])
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
        s[b] = Model(base, rebalance, seed).fit(Xtr.iloc[a], ytr[a]).score(Xtr.iloc[b])
    cut = fit_thresholds if decision == "qwk_cuts" else fit_thresholds_balanced
    return apply_thresholds(full.score(X.iloc[va]), cut(ytr, s, labels), labels)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    fold_rows, seed_rows = [], []
    for name, base, rebalance, decision in VARIANTS:
        for seed in OUTER_SEEDS:
            pred = np.zeros(len(y), int)
            fq = []
            for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
                pred[va] = run_fold(name, base, rebalance, decision, X, y, tr, va, labels, seed * 10 + k)
                fq.append(qwk(y[va], pred[va]))
                fold_rows.append(dict(variant=name, seed=seed, fold=k, qwk=fq[-1]))
            m = metrics(y, pred, np.array(fq))
            m.update(variant=name, seed=seed, recall_5=(pred[y == 5] == 5).mean(), recall_6=(pred[y == 6] == 6).mean(),
                     recall_7=(pred[y == 7] == 7).mean())
            seed_rows.append(m)
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RESULTS / "alcohol_imbalance_folds.csv", index=False, float_format="%.6f")
    ref = folds[folds.variant == "tree"].set_index(["seed", "fold"]).qwk
    summ = pd.DataFrame(seed_rows).groupby("variant", sort=False).mean(numeric_only=True).drop(columns="seed")
    summ.insert(1, "qwk_sd", folds.groupby("variant", sort=False).qwk.std(ddof=0))
    d = folds.set_index(["seed", "fold"]).groupby("variant", sort=False).qwk.apply(lambda s: s - ref)
    summ.insert(2, "minus_tree", d.groupby(level=0).mean())
    summ.insert(3, "folds_better", d.groupby(level=0).apply(lambda s: int((s > 0).sum())))
    summ.insert(4, "folds_worse", d.groupby(level=0).apply(lambda s: int((s < 0).sum())))
    summ = summ.reset_index()
    summ.to_csv(RESULTS / "alcohol_imbalance_summary.csv", index=False, float_format="%.6f")
    cols = ["variant", "qwk", "minus_tree", "folds_better", "folds_worse", "balanced_acc", "recall_3_4",
            "precision_3_4", "recall_8", "precision_8", "recall_5", "recall_6", "recall_7", "n_pred_3_4", "n_pred_8"]
    with pd.option_context("display.width", 250):
        print(summ[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # what each rebalanced tree predicts, alcohol band by band (fitted on all of train)
    grid = pd.DataFrame({"alcohol": np.round(np.arange(8.4, 14.91, 0.01), 2)})
    rules = []
    for name, base, rebalance, decision in VARIANTS:
        m = Model(base, rebalance, 42).fit(X, y)
        if decision == "argmax":
            cls = m.argmax(grid)
        else:
            s = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
                s[b] = Model(base, rebalance, 42).fit(X.iloc[a], y[a]).score(X.iloc[b])
            cut = fit_thresholds if decision == "qwk_cuts" else fit_thresholds_balanced
            cls = apply_thresholds(m.score(grid), cut(y, s, labels), labels)
        ch = np.r_[True, cls[1:] != cls[:-1]]
        rules.append(dict(variant=name, rule=", ".join(f">= {a:.2f}: {c}" for a, c in zip(grid.alcohol[ch], cls[ch]))))
    rules = pd.DataFrame(rules)
    rules.to_csv(RESULTS / "alcohol_imbalance_leaves.csv", index=False)
    print("\nclass by alcohol (fitted on all of train):")
    for _, r in rules.iterrows():
        print(f"  {r.variant:26s} {r.rule}")

    # figure: QWK and balanced accuracy per variant, one row each (sorted by QWK)
    s = summ.sort_values("qwk").reset_index(drop=True)
    colour = [BLUE if v in ("tree", "isotonic", "tree_clf") else GREY for v in s.variant]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=True, gridspec_kw=dict(width_ratios=[1.4, 1]))
    yy = np.arange(len(s))
    ax1.hlines(yy, s.qwk.min() - 0.01, s.qwk, color=GRID, linewidth=1)
    ax1.scatter(s.qwk, yy, s=40, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
    ax1.axvline(s.loc[s.variant == "tree", "qwk"].item(), color=TEXT, linewidth=0.8, linestyle=":")
    for i, r in s.iterrows():
        ax1.annotate(f"{r.qwk:.3f}", (r.qwk, i), xytext=(6, 0), textcoords="offset points", va="center",
                     fontsize=7.5, color=TEXT)
    ax1.set_yticks(yy)
    ax1.set_yticklabels(s.variant, fontsize=8.5)
    ax1.set_xlim(s.qwk.min() - 0.01, s.qwk.max() + 0.03)
    ax1.set_xlabel("QWK (mean of 15 outer folds); dotted = E34 tree")
    ax2.hlines(yy, s.balanced_acc.min() - 0.005, s.balanced_acc, color=GRID, linewidth=1)
    ax2.scatter(s.balanced_acc, yy, s=40, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
    ax2.axvline(s.loc[s.variant == "tree", "balanced_acc"].item(), color=TEXT, linewidth=0.8, linestyle=":")
    ax2.set_xlim(s.balanced_acc.min() - 0.005, s.balanced_acc.max() + 0.005)
    ax2.set_xlabel("balanced accuracy (mean recall of the 6 classes)")
    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Alcohol-only rebalancing: blue = unweighted base models, grey = rebalanced or other decisions",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_imbalance.png", dpi=150)
    plt.close(fig)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
