"""E44: HistGradientBoostingRegressor (alcohol only and all features) and LinearSVR on all features.

Variants (score = regression output, classes from QWK cut points):
  alcohol only
    tree             E34 depth-3 tree, min leaf 100 (reference)
    isotonic         E38 Iso(bin=0.2, cap=12.65) (reference)
    hgb_alc          HistGradientBoostingRegressor, settings of lgbm_reg (lr 0.01, 7 leaves, min leaf 100, L2 5, 800 trees)
    hgb_alc_mono     the same with monotonic_cst=+1 on alcohol (forbids the dip above 12.7 %)
  all 11 features
    lgbm_reg         LightGBM with LGBM_BASE, 800 trees (reference, base_models.py)
    hgb_all          HistGradientBoostingRegressor with the same settings (no row/column subsampling: HGB has none)
    ridge_all        RidgeCV on standardised features (E01 baseline)
    svr_all          LinearSVR(epsilon=0, C=1) on standardised features (L1 loss)
    svr_all_eps0.5   LinearSVR(epsilon=0.5, C=1)
    svr_all_steps    svr_all + 0/1 indicators alcohol >= 10, 11, 12 (the step effect a line cannot fit)

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points fitted on 4-fold inner OOF
scores of each outer training set. Alcohol-only variants are paired against `tree`, all-feature ones against
`lgbm_reg`.

Usage:  .venv/Scripts/python src/hgb_svr.py      (a few minutes)
Writes results/hgb_svr_{folds,summary,coefs}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ROOT, STEP_NAMES, TARGET, alcohol_steps, apply_thresholds, fit_thresholds,  # noqa: E402
                    load_data, qwk)

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
ALC = ["alcohol"]
HGB = dict(learning_rate=0.01, max_leaf_nodes=7, min_samples_leaf=100, l2_regularization=5.0, max_iter=800,
           early_stopping=False, random_state=42)


def add_steps(X):
    X = pd.DataFrame(X, columns=FEATURES)
    return np.column_stack([X.to_numpy(float), alcohol_steps(X)])


def svr(eps=0.0):
    return LinearSVR(epsilon=eps, C=1.0, dual="auto", max_iter=200_000, random_state=42)


# name: (features, reference, factory)
VARIANTS = {
    "tree": (ALC, "tree", lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)),
    "isotonic": (ALC, "tree", lambda: Iso(bin=0.2, cap=12.65)),
    "hgb_alc": (ALC, "tree", lambda: HistGradientBoostingRegressor(**HGB)),
    "hgb_alc_mono": (ALC, "tree", lambda: HistGradientBoostingRegressor(monotonic_cst=[1], **HGB)),
    "lgbm_reg": (FEATURES, "lgbm_reg", lambda: LGBMRegressor(n_estimators=800, **LGBM_BASE)),
    "hgb_all": (FEATURES, "lgbm_reg", lambda: HistGradientBoostingRegressor(**HGB)),
    "ridge_all": (FEATURES, "lgbm_reg", lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))),
    "svr_all": (FEATURES, "lgbm_reg", lambda: make_pipeline(StandardScaler(), svr())),
    "svr_all_eps0.5": (FEATURES, "lgbm_reg", lambda: make_pipeline(StandardScaler(), svr(0.5))),
    "svr_all_steps": (FEATURES, "lgbm_reg",
                      lambda: make_pipeline(FunctionTransformer(add_steps), StandardScaler(), svr())),
}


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
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for name, (cols, _, make) in VARIANTS.items():
        X = train[cols]
        for seed in OUTER_SEEDS:
            for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
                pred = run_fold(make, X, y, tr, va, labels, seed * 10 + k)
                rows.append(dict(variant=name, seed=seed, fold=k, qwk=qwk(y[va], pred),
                                 n_pred_8=int((pred == 8).sum()), n_pred_3_4=int((pred <= 4).sum())))
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "hgb_svr_folds.csv", index=False, float_format="%.6f")
    by = {n: folds[folds.variant == n].set_index(["seed", "fold"]) for n in VARIANTS}
    summ = []
    for name, (cols, ref, _) in VARIANTS.items():
        f, d = by[name], by[name].qwk - by[ref].qwk
        summ.append(dict(variant=name, features="alcohol" if cols == ALC else "all", reference=ref,
                         qwk=f.qwk.mean(), qwk_sd=f.qwk.std(ddof=0), minus_ref=d.mean(), minus_ref_sd=d.std(ddof=0),
                         folds_better=int((d > 0).sum()), folds_worse=int((d < 0).sum()),
                         n_pred_8=f.n_pred_8.sum() / len(OUTER_SEEDS), n_pred_3_4=f.n_pred_3_4.sum() / len(OUTER_SEEDS)))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "hgb_svr_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # coefficients of the linear models on all of train (standardised features: quality change per 1 SD)
    coefs = {}
    for name in ("ridge_all", "svr_all", "svr_all_eps0.5", "svr_all_steps"):
        m = VARIANTS[name][2]().fit(train[FEATURES], y)
        names = FEATURES + (STEP_NAMES if name == "svr_all_steps" else [])
        coefs[name] = pd.Series(np.ravel(m[-1].coef_), index=names)
    coefs = pd.DataFrame(coefs)
    coefs = coefs.reindex(coefs.svr_all[FEATURES].abs().sort_values(ascending=False).index.tolist() + STEP_NAMES)
    coefs.index.name = "feature"
    coefs.to_csv(RESULTS / "hgb_svr_coefs.csv", float_format="%.4f")
    print("\nstandardised coefficients (quality per 1 SD), fitted on all of train:")
    print(coefs.to_string(float_format=lambda v: f"{v:+.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
