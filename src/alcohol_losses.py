"""E41: the alcohol-only decision tree and isotonic regression trained on other losses than squared error.

E34-E39 fit both models on squared error (MSE) and bring QWK in only through the cut points. Three loss families:

1. CORAL-style cumulative binary tasks, K - 1 = 5 targets 1[c > k] (k = 3..7)
    tree_coral        one DecisionTreeClassifier (log loss = BCE) per threshold, score = sum_k P(c > k)
    tree_cum_brier    ONE multi-output regression tree on the 5 indicators: every split minimises the summed Brier
                      score of the cumulative probabilities (= squared EMD between predicted and true CDF). The leaf
                      means of nested indicators are rank-consistent by construction, which is CORAL's goal.
                      score = sum_k P(c > k)
    iso_coral         one isotonic fit per threshold (same bin 0.2 / cap 12.65 as the base), score = sum_k P(c > k)
                      after making the cumulative curve non-increasing in k (cummin)

2. Calibration losses on the class probabilities (proper scoring rules), score = expected class
    tree_logloss      DecisionTreeClassifier(criterion="log_loss")
    tree_gini         DecisionTreeClassifier(criterion="gini"); Gini impurity is the Brier score (= E39 tree_clf)
    isotonic          per-threshold PAV fits are calibrated P(c > k) under *every* proper scoring rule at once
                      (log loss, Brier, ...: PAV minimises all Bregman divergences), so option 2 for isotonic is
                      iso_coral itself; it is not run twice.

3. Cost-sensitive losses using the QWK cost (i - j)^2 (or |i - j|)
    tree_cost         a hand-written one-feature tree whose node impurity is the QWK numerator cost of the node's
                      best single class: min_j sum_i (c_i - j)^2, j an integer class. Leaves predict that class.
    tree_qwk_w        the MSE tree with class weights w_c = E_J[(c - J)^2], J drawn from the class frequencies: the
                      cost a class carries in the QWK denominator (chance agreement), normalised to mean 1
    tree_mae          DecisionTreeRegressor(criterion="absolute_error"): linear cost |i - j|, leaves predict medians
    iso_cost          monotone step function of alcohol onto integer classes minimising sum (c - j)^2, solved
                      exactly by dynamic programming over the alcohol bins (isotonic regression restricted to classes)
    iso_l1            the same DP with |c - j| (isotonic median regression)
    iso_qwk_w         isotonic MSE fit with the tree_qwk_w weights

References: tree_mse = E34 tree (depth 3, min leaf 100), iso_mse = E38 isotonic (alcohol floored to 0.2, flat mean
above 12.65 %). Every tree has depth 3 and min leaf 100; every isotonic variant uses the same floor and cap.

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; cut points fitted for QWK on 4-fold inner
OOF scores, model refitted on the outer training set, scored on the held-out fold. `qwk_direct` uses each loss's own
decision without cut points: round(score) for regression scores, argmax for classifiers, the number of P(c > k) > 0.5
for CORAL, the predicted class for the cost models.

Usage:  .venv/Scripts/python src/alcohol_losses.py      (well under a minute)
Writes results/alcohol_losses_{folds,summary,rules}.csv and figures/alcohol_losses.png.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
OUTER_SEEDS = (2026, 2027, 2028)
DEPTH, LEAF = 3, 100
BIN, CAP = 0.2, 12.65
LABELS = np.arange(3, 9)
K = len(LABELS)
BLUE, RED, GREY, TEXT, GRID = "#257de0", "#dc3c3d", "#999999", "#191919", "#e7e7e7"


def qwk_weights(y):
    """Class weight w_c = E_J[(c - J)^2] under the class frequencies, normalised so the sample mean is 1."""
    p = np.array([(y == c).mean() for c in LABELS])
    wc = np.array([(p * (c - LABELS) ** 2).sum() for c in LABELS])
    w = wc[np.searchsorted(LABELS, y)]
    return w / w.mean()


def alc(X):
    return np.ravel(np.asarray(X["alcohol"], dtype=float))


def floored(a):
    return np.floor(a / BIN + 1e-9) * BIN


# ------------------------------------------------------------------------------------------------ models
class Model:
    """fit(X, y) -> self; score(X) -> continuous score; direct(X) -> class without cut points."""

    def direct(self, X):
        return np.clip(np.rint(self.score(X)), LABELS[0], LABELS[-1]).astype(int)


class TreeReg(Model):
    def __init__(self, criterion="squared_error", weighted=False):
        self.criterion, self.weighted = criterion, weighted

    def fit(self, X, y):
        w = qwk_weights(y) if self.weighted else None
        self.m = DecisionTreeRegressor(criterion=self.criterion, max_depth=DEPTH, min_samples_leaf=LEAF,
                                       random_state=42).fit(X, y, sample_weight=w)
        return self

    def score(self, X):
        return self.m.predict(X)


class TreeClf(Model):
    def __init__(self, criterion):
        self.criterion = criterion

    def fit(self, X, y):
        self.m = DecisionTreeClassifier(criterion=self.criterion, max_depth=DEPTH, min_samples_leaf=LEAF,
                                        random_state=42).fit(X, y)
        return self

    def proba(self, X):
        p = np.zeros((len(X), K))
        p[:, np.searchsorted(LABELS, self.m.classes_)] = self.m.predict_proba(X)
        return p

    def score(self, X):
        return self.proba(X) @ LABELS

    def direct(self, X):
        return LABELS[self.proba(X).argmax(1)]


class TreeCoral(Model):
    """One log-loss classifier tree per threshold 1[c > k]."""

    def fit(self, X, y):
        self.ms = [DecisionTreeClassifier(criterion="log_loss", max_depth=DEPTH, min_samples_leaf=LEAF,
                                          random_state=42).fit(X, (y > k).astype(int)) for k in LABELS[:-1]]
        return self

    def cum(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.ms])

    def score(self, X):
        return LABELS[0] + self.cum(X).sum(1)

    def direct(self, X):
        return LABELS[0] + (self.cum(X) > 0.5).sum(1)


class TreeCumBrier(Model):
    """One multi-output regression tree on the 5 cumulative indicators (summed Brier = squared EMD)."""

    def fit(self, X, y):
        Y = np.column_stack([(y > k) for k in LABELS[:-1]]).astype(float)
        self.m = DecisionTreeRegressor(max_depth=DEPTH, min_samples_leaf=LEAF, random_state=42).fit(X, Y)
        return self

    def cum(self, X):
        return self.m.predict(X)

    def score(self, X):
        return LABELS[0] + self.cum(X).sum(1)

    def direct(self, X):
        return LABELS[0] + (self.cum(X) > 0.5).sum(1)


class TreeCost(Model):
    """One-feature tree grown greedily on the QWK cost impurity min_j sum_i (c_i - j)^2 (j an integer class).

    Splits are searched exhaustively between consecutive distinct alcohol values; a split is made only if it lowers
    the cost (a node whose children keep the same best class gains nothing, so this impurity stops early)."""

    def fit(self, X, y):
        a = alc(X)
        self.vals = np.unique(a)
        idx = np.searchsorted(self.vals, a)
        self.counts = np.zeros((len(self.vals), K))
        np.add.at(self.counts, (idx, np.searchsorted(LABELS, y)), 1.0)
        self.D = (LABELS[:, None] - LABELS[None, :]) ** 2  # true class x predicted class
        self.leaves = []  # (lo value index, hi value index exclusive, class)
        self._grow(0, len(self.vals), 0)
        self.leaves.sort()
        self.edges = np.array([self.vals[lo] for lo, _, _ in self.leaves])
        self.cls = np.array([c for _, _, c in self.leaves])
        return self

    def _node(self, n):
        costs = n @ self.D
        return costs.min(), LABELS[costs.argmin()]

    def _grow(self, lo, hi, depth):
        tot = self.counts[lo:hi].sum(0)
        cost, cls = self._node(tot)
        best = None
        if depth < DEPTH and tot.sum() >= 2 * LEAF:
            left = np.cumsum(self.counts[lo:hi], 0)
            for s in range(1, hi - lo):
                nl, nr = left[s - 1], tot - left[s - 1]
                if nl.sum() < LEAF or nr.sum() < LEAF:
                    continue
                gain = cost - self._node(nl)[0] - self._node(nr)[0]
                if gain > 1e-9 and (best is None or gain > best[0]):
                    best = (gain, lo + s)
        if best is None:
            self.leaves.append((lo, hi, cls))
        else:
            self._grow(lo, best[1], depth + 1)
            self._grow(best[1], hi, depth + 1)

    def direct(self, X):
        # a new value goes to the leaf whose range starts at or below it (midpoints would also be reasonable)
        return self.cls[np.clip(np.searchsorted(self.edges, alc(X), side="right") - 1, 0, len(self.cls) - 1)]

    def score(self, X):
        return self.direct(X).astype(float)


class Iso(Model):
    """E38 isotonic: alcohol floored to 0.2, isotonic (weighted) least squares up to 12.65 %, flat mean above."""

    def __init__(self, weighted=False):
        self.weighted = weighted

    def fit(self, X, y, w=None):
        a = alc(X)
        y = np.asarray(y, dtype=float)
        if w is None:
            w = qwk_weights(y.astype(int)) if self.weighted else np.ones(len(y))
        low = a <= CAP
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(floored(a[low]), y[low], sample_weight=w[low])
        self.top = float(np.average(y[~low], weights=w[~low])) if (~low).any() else None
        return self

    def score(self, X):
        a = alc(X)
        p = self.iso.predict(floored(a))
        if self.top is not None:
            p[a > CAP] = self.top
        return p


class IsoCoral(Model):
    """One isotonic fit per threshold 1[c > k]; the cumulative curve is made non-increasing in k."""

    def fit(self, X, y):
        self.ms = [Iso().fit(X, (np.asarray(y) > k).astype(float)) for k in LABELS[:-1]]
        return self

    def cum(self, X, repair=True):
        c = np.column_stack([m.score(X) for m in self.ms])
        return np.minimum.accumulate(c, axis=1) if repair else c

    def score(self, X):
        return LABELS[0] + self.cum(X).sum(1)

    def direct(self, X):
        return LABELS[0] + (self.cum(X) > 0.5).sum(1)


class IsoClass(Model):
    """Monotone non-decreasing step function from the alcohol bins onto integer classes, minimising sum cost(c, j)
    by dynamic programming; flat best class above the cap. cost = (c - j)^2 ('sq') or |c - j| ('abs')."""

    def __init__(self, cost="sq"):
        self.cost = cost

    def fit(self, X, y):
        a = alc(X)
        y = np.asarray(y)
        D = np.abs(LABELS[:, None] - LABELS[None, :]).astype(float)
        D = D ** 2 if self.cost == "sq" else D
        low = a <= CAP
        b = floored(a[low])
        self.bins = np.unique(b)
        C = np.zeros((len(self.bins), K))
        np.add.at(C, (np.searchsorted(self.bins, b), np.searchsorted(LABELS, y[low])), 1.0)
        cost = C @ D  # bin x predicted class
        dp = np.zeros_like(cost)
        arg = np.zeros(cost.shape, int)
        dp[0] = cost[0]
        for i in range(1, len(self.bins)):
            run = np.minimum.accumulate(dp[i - 1])
            arg[i] = [int(np.argmin(dp[i - 1][: j + 1])) for j in range(K)]
            dp[i] = cost[i] + run
        j = int(dp[-1].argmin())
        out = np.zeros(len(self.bins), int)
        for i in range(len(self.bins) - 1, -1, -1):
            out[i] = j
            j = arg[i][j]
        self.cls = LABELS[out]
        top = np.bincount(np.searchsorted(LABELS, y[~low]), minlength=K) @ D if (~low).any() else None
        self.top = None if top is None else LABELS[int(top.argmin())]
        return self

    def direct(self, X):
        a = alc(X)
        i = np.clip(np.searchsorted(self.bins, floored(a) + 1e-9, side="right") - 1, 0, len(self.bins) - 1)
        p = self.cls[i].copy()
        if self.top is not None:
            p[a > CAP] = self.top
        return p

    def score(self, X):
        return self.direct(X).astype(float)


VARIANTS = {
    # name: (family, loss group, factory)
    "tree_mse": ("tree", "0 reference (MSE)", lambda: TreeReg()),
    "tree_coral": ("tree", "1 CORAL", lambda: TreeCoral()),
    "tree_cum_brier": ("tree", "1 CORAL", lambda: TreeCumBrier()),
    "tree_logloss": ("tree", "2 calibration", lambda: TreeClf("log_loss")),
    "tree_gini": ("tree", "2 calibration", lambda: TreeClf("gini")),
    "tree_cost": ("tree", "3 QWK cost", lambda: TreeCost()),
    "tree_qwk_w": ("tree", "3 QWK cost", lambda: TreeReg(weighted=True)),
    "tree_mae": ("tree", "3 QWK cost", lambda: TreeReg("absolute_error")),
    "iso_mse": ("isotonic", "0 reference (MSE)", lambda: Iso()),
    "iso_coral": ("isotonic", "1 CORAL = 2 calibration", lambda: IsoCoral()),
    "iso_cost": ("isotonic", "3 QWK cost", lambda: IsoClass("sq")),
    "iso_l1": ("isotonic", "3 QWK cost", lambda: IsoClass("abs")),
    "iso_qwk_w": ("isotonic", "3 QWK cost", lambda: Iso(weighted=True)),
}


def evaluate(make, X, y, tr, va, seed):
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
        s[b] = make().fit(Xtr.iloc[a], ytr[a]).score(Xtr.iloc[b])
    thr = fit_thresholds(ytr, s, LABELS)
    m = make().fit(Xtr, ytr)
    pred = apply_thresholds(m.score(X.iloc[va]), thr, LABELS)
    return qwk(y[va], pred), qwk(y[va], m.direct(X.iloc[va])), pred


def rule(make, X, y):
    """Class by alcohol of the model fitted on all of train, cut points from 5-fold OOF scores."""
    s = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        s[b] = make().fit(X.iloc[a], y[a]).score(X.iloc[b])
    thr = fit_thresholds(y, s, LABELS)
    grid = pd.DataFrame({"alcohol": np.round(np.arange(8.0, 14.21, 0.01), 2)})
    cls = apply_thresholds(make().fit(X, y).score(grid), thr, LABELS)
    ch = np.r_[True, cls[1:] != cls[:-1]]
    return ", ".join(f">= {a:.2f}: {c}" for a, c in zip(grid.alcohol[ch], cls[ch])), qwk(y, apply_thresholds(s, thr, LABELS))


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    splits = [(seed, k, tr, va) for seed in OUTER_SEEDS
              for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1)]

    rows = []
    for name, (family, group, make) in VARIANTS.items():
        for seed, k, tr, va in splits:
            q_cut, q_dir, pred = evaluate(make, X, y, tr, va, seed * 10 + k)
            rows.append(dict(variant=name, family=family, loss=group, seed=seed, fold=k, qwk_cuts=q_cut,
                             qwk_direct=q_dir, n_pred_8=int((pred == 8).sum()), n_pred_4=int((pred <= 4).sum())))
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_losses_folds.csv", index=False, float_format="%.6f")

    key = ["seed", "fold"]
    ref = {fam: folds[folds.variant == r].set_index(key).qwk_cuts
           for fam, r in [("tree", "tree_mse"), ("isotonic", "iso_mse")]}
    summ = []
    for name, g in folds.groupby("variant", sort=False):
        o = g.set_index(key).qwk_cuts
        d = o - ref[g.family.iloc[0]]
        summ.append(dict(variant=name, family=g.family.iloc[0], loss=g.loss.iloc[0], qwk_cuts=o.mean(),
                         qwk_cuts_sd=o.std(ddof=0), vs_mse=d.mean(), vs_mse_sd=d.std(ddof=0),
                         folds_better=int((d > 1e-12).sum()), folds_worse=int((d < -1e-12).sum()),
                         qwk_direct=g.qwk_direct.mean(), n_pred_8_per_fold=g.n_pred_8.mean(),
                         n_pred_3_4_per_fold=g.n_pred_4.mean()))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_losses_summary.csv", index=False, float_format="%.6f")
    print("\n15 outer folds, cut points nested; vs_mse is paired against the MSE model of the same family:")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    rules = []
    for name, (family, group, make) in VARIANTS.items():
        r, q = rule(make, X, y)
        rules.append(dict(variant=name, oof_qwk_all_train=q, class_by_alcohol=r))
        print(f"  {name:15s} OOF {q:.4f}  {r}")
    pd.DataFrame(rules).to_csv(RESULTS / "alcohol_losses_rules.csv", index=False, float_format="%.6f")

    # figure: paired difference to the MSE model, per family
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, fam in zip(axes, ["tree", "isotonic"]):
        s = summ[(summ.family == fam) & ~summ.variant.str.endswith("_mse")].iloc[::-1]
        yy = np.arange(len(s))
        col = [BLUE if v >= 0 else RED for v in s.vs_mse]
        ax.barh(yy, s.vs_mse, xerr=s.vs_mse_sd, color=col, height=0.6, error_kw=dict(ecolor=GREY, lw=1))
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{v}  ({lo.split(' ', 1)[1]})" for v, lo in zip(s.variant, s.loss)], fontsize=8.5)
        ax.axvline(0, color=TEXT, lw=0.8)
        base = summ[summ.variant == ("tree_mse" if fam == "tree" else "iso_mse")].qwk_cuts.iloc[0]
        ax.set_title(f"{fam}: QWK minus the MSE {fam} ({base:.4f})", loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("paired QWK difference, 15 folds (bar: mean, line: SD)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Alcohol-only models trained on CORAL, calibration and QWK-cost losses (E41)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_losses.png", dpi=150)
    plt.close(fig)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
