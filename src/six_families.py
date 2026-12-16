"""E68: six model families on all 11 features -- do they make different mistakes, and does an ensemble of them help?

Families: CatBoost (`cat_reg`), LightGBM (`lgbm_reg`), MLP (`mlp_face`, 11 -> 30 -> 20 -> 5 -> 1, no step inputs),
decision tree, ridge regression, XGBoost. The first three are read from oof/; this script adds the other three to
oof/ with base_models.run_cv (same folds, seed 42):
    xgb_reg     XGBRegressor with E65's --final Optuna parameters (tuned on all train rows: slightly optimistic)
    ridge       StandardScaler + RidgeCV(alphas 1e-3..1e3) on the 11 raw features
    dtree_all   DecisionTreeRegressor(max_depth=6, min_samples_leaf=100) on all 11 features (set a priori, like S5's
                min leaf 100; not tuned)

Error analysis on held-out classes: each model's cut points are fitted on 4/5 of its OOF scores and applied to the
other 1/5 (outer StratifiedKFold seed 2026, as in ensemble.py), so every class used below is out of sample.
    - pairwise: class agreement, Jaccard of the error sets, P(B wrong | A wrong), same wrong class when both wrong,
      correlation of the score residuals (y - score, scores z-scored first)
    - all six: wines right for all / wrong for all, against the count independent errors would give
    - oracle: wines at least one model gets right (an upper bound no combiner reaches)
    - majority vote (ties to the more common class, as in E67's mode vote)
The blends (avg, nnls, hill, stack_lr) come from `ensemble.py --models ... --tag six_families`.

Usage:  .venv/Scripts/python src/six_families.py [--force]
Writes oof/{xgb_reg,ridge,dtree_all}.npz, results/six_families_{pairs,summary}.csv.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import OOF_DIR, run_cv  # noqa: E402
from common import FEATURES, ROOT, SEED, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
SIX = ["cat_reg", "lgbm_reg", "mlp_face", "dtree_all", "ridge", "xgb_reg"]


def fit_xgb(X_tr, y_tr, X_list, labels):
    from xgboost import XGBRegressor
    p = pd.read_csv(RESULTS / "xgb_optuna_final_params.csv").iloc[0]
    m = XGBRegressor(n_estimators=int(p.n_estimators), learning_rate=p.learning_rate, max_depth=int(p.max_depth),
                     min_child_weight=p.min_child_weight, subsample=p.subsample, colsample_bytree=p.colsample_bytree,
                     reg_lambda=p.reg_lambda, reg_alpha=p.reg_alpha, gamma=p.gamma, tree_method="hist",
                     random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
    return [(m.predict(X), None) for X in X_list]


def fit_ridge(X_tr, y_tr, X_list, labels):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X_tr, y_tr)
    return [(m.predict(X), None) for X in X_list]


def fit_dtree(X_tr, y_tr, X_list, labels):
    from sklearn.tree import DecisionTreeRegressor
    m = DecisionTreeRegressor(max_depth=6, min_samples_leaf=100, random_state=SEED).fit(X_tr, y_tr)
    return [(m.predict(X), None) for X in X_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute the three new OOF files")
    args = ap.parse_args()

    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    for name, fit in dict(xgb_reg=fit_xgb, ridge=fit_ridge, dtree_all=fit_dtree).items():
        if args.force or not (OOF_DIR / f"{name}.npz").exists():
            run_cv(name, fit, X, y, X_test, labels)

    S = {m: np.load(OOF_DIR / f"{m}.npz")["oof_score"] for m in SIX}
    n = len(y)
    C = {m: np.zeros(n, dtype=int) for m in SIX}  # held-out classes
    fold_q = {m: [] for m in SIX + ["vote"]}
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(n), y))
    for tr, va in outer:
        for m in SIX:
            thr = fit_thresholds(y[tr], S[m][tr], labels)
            C[m][va] = apply_thresholds(S[m][va], thr, labels)
            fold_q[m].append(qwk(y[va], C[m][va]))
        prior = pd.Series(y[tr]).value_counts(normalize=True)
        M = np.column_stack([C[m][va] for m in SIX])
        counts = np.stack([(M == c).sum(1) for c in labels], 1)
        key = np.where(counts == counts.max(1, keepdims=True), prior.reindex(labels).to_numpy()[None, :], -np.inf)
        fold_q["vote"].append(qwk(y[va], labels[key.argmax(1)]))

    wrong = {m: C[m] != y for m in SIX}
    z = {m: (S[m] - S[m].mean()) / S[m].std() for m in SIX}
    yz = (y - y.mean()) / y.std()
    pairs = []
    for a, b in combinations(SIX, 2):
        both = wrong[a] & wrong[b]
        pairs.append(dict(
            a=a, b=b, agree=(C[a] == C[b]).mean(),
            jaccard=both.sum() / (wrong[a] | wrong[b]).sum(),
            p_b_wrong_given_a=both.sum() / wrong[a].sum(),
            same_wrong_class=(C[a][both] == C[b][both]).mean(),
            resid_corr=np.corrcoef(yz - z[a], yz - z[b])[0, 1]))
    pairs = pd.DataFrame(pairs)

    W = np.column_stack([wrong[m] for m in SIX])
    p_wrong = W.mean(0)
    summary = pd.DataFrame([dict(model=m, qwk_mean=np.mean(fold_q[m]), qwk_std=np.std(fold_q[m]),
                                 accuracy=1 - wrong[m].mean() if m in wrong else np.nan) for m in SIX + ["vote"]])
    RESULTS.mkdir(exist_ok=True)
    pairs.to_csv(RESULTS / "six_families_pairs.csv", index=False)
    summary.to_csv(RESULTS / "six_families_summary.csv", index=False)

    with pd.option_context("display.width", 200):
        print("\nheld-out QWK (cut points fitted on the other 4/5):")
        print(summary.to_string(index=False, float_format="%.4f"))
        print("\npairs:")
        print(pairs.to_string(index=False, float_format="%.3f"))
    print(f"\nwrong for all 6: {W.all(1).sum():,}  (independent errors would give {n * p_wrong.prod():,.0f})")
    print(f"right for all 6: {(~W).all(1).sum():,}  (independent: {n * (1 - p_wrong).prod():,.0f})")
    print(f"oracle (at least one right): {(~W).any(1).mean():.3f}  vs best single accuracy {1 - p_wrong.min():.3f}")
    tree_models = ["cat_reg", "lgbm_reg", "xgb_reg"]
    tw = np.column_stack([wrong[m] for m in tree_models]).all(1)
    print(f"wines all 3 boosted models get wrong: {tw.sum():,}; of those, right for "
          + ", ".join(f"{m} {(~wrong[m][tw]).mean():.1%}" for m in ["mlp_face", "dtree_all", "ridge"]))


if __name__ == "__main__":
    main()
