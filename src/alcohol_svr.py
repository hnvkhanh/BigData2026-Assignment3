"""E43: LinearSVR on alcohol alone.

    quality ~ b0 + b1 * alcohol,  fitted with the epsilon-insensitive loss (LinearSVR)

LinearSVR minimises 0.5 * w^2 + C * sum max(0, |y - f(x)| - epsilon) (or the squared version). Errors inside the
epsilon tube cost nothing, larger ones grow linearly, so the fit is median-like and robust to outliers.

With one feature, any line with a positive slope keeps alcohol's order, and QWK cut points only see that order. So
every variant here is "cut alcohol at 5 places", the same model family as E35 degree 1 (OLS). What can differ is
(a) the sign of the slope and (b) small differences from where the inner-OOF cut points land.

Variants (alcohol standardised inside a pipeline):
    ols                 LinearRegression (= E35 degree 1)
    svr_eps0_C1         LinearSVR(epsilon=0, C=1), L1 loss (median regression with a tiny L2 penalty)
    svr_eps0.5_C1       LinearSVR(epsilon=0.5, C=1)
    svr_eps0_C0.01      LinearSVR(epsilon=0, C=0.01): strong shrinkage of the slope
    svr_sq_eps0_C1      LinearSVR(loss='squared_epsilon_insensitive', epsilon=0) = ridge-like
    tree, isotonic      E34 / E38 references (depth-3 tree min leaf 100; Iso(bin=0.2, cap=12.65))

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points fitted on 4-fold inner OOF
scores of each outer training set; paired against the depth-3 alcohol tree on the same folds.

Usage:  .venv/Scripts/python src/alcohol_svr.py      (well under a minute)
Writes results/alcohol_svr_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from common import ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)


def svr(eps, C, loss="epsilon_insensitive"):
    return lambda: make_pipeline(StandardScaler(), LinearSVR(epsilon=eps, C=C, loss=loss, dual="auto",
                                                             max_iter=100_000, random_state=42))


VARIANTS = {
    "tree": lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42),
    "isotonic": lambda: Iso(bin=0.2, cap=12.65),
    "ols": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "svr_eps0_C1": svr(0.0, 1.0),
    "svr_eps0.5_C1": svr(0.5, 1.0),
    "svr_eps0_C0.01": svr(0.0, 0.01),
    "svr_sq_eps0_C1": svr(0.0, 1.0, "squared_epsilon_insensitive"),
}


def line(m):
    """Intercept and slope per % alcohol, in original units, written as b0 + b1 * (alcohol - 10)."""
    sc, lin = m[0], m[-1]
    b1 = float(np.ravel(lin.coef_)[0]) / sc.scale_[0]
    b0 = float(np.ravel(lin.intercept_)[0]) - b1 * sc.mean_[0]
    return b0 + 10 * b1, b1


def run_fold(make, X, y, tr, va, labels, seed):
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
        s[b] = make().fit(Xtr.iloc[a], ytr[a]).predict(Xtr.iloc[b])
    thr = fit_thresholds(ytr, s, labels)
    return apply_thresholds(make().fit(Xtr, ytr).predict(X.iloc[va]), thr, labels)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for name, make in VARIANTS.items():
        for seed in OUTER_SEEDS:
            for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
                pred = run_fold(make, X, y, tr, va, labels, seed * 10 + k)
                rows.append(dict(variant=name, seed=seed, fold=k, qwk=qwk(y[va], pred),
                                 n_pred_8=int((pred == 8).sum()), n_pred_3_4=int((pred <= 4).sum())))
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_svr_folds.csv", index=False, float_format="%.6f")
    ref = folds[folds.variant == "tree"].set_index(["seed", "fold"]).qwk
    ols = folds[folds.variant == "ols"].set_index(["seed", "fold"]).qwk
    summ = []
    for name, make in VARIANTS.items():
        f = folds[folds.variant == name].set_index(["seed", "fold"])
        d, do = f.qwk - ref, f.qwk - ols
        r = dict(variant=name, qwk=f.qwk.mean(), qwk_sd=f.qwk.std(ddof=0), minus_tree=d.mean(),
                 folds_better=int((d > 0).sum()), folds_worse=int((d < 0).sum()), minus_ols=do.mean(),
                 max_abs_minus_ols=do.abs().max(), n_pred_8=f.n_pred_8.sum() / len(OUTER_SEEDS),
                 n_pred_3_4=f.n_pred_3_4.sum() / len(OUTER_SEEDS))
        if name not in ("tree", "isotonic"):
            r["intercept_at_10pct"], r["slope_per_pct"] = line(make().fit(X, y))
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_svr_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
