"""Baseline: 5-fold CV of a regressor on `quality`, with QWK-optimised rounding thresholds.

Usage (from the repo root):
    python src/train.py --model lgbm      # gradient boosting (explain post hoc with SHAP)
    python src/train.py --model ebm       # Explainable Boosting Machine (intrinsically interpretable)
    python src/train.py --model ridge     # linear baseline (intrinsically interpretable)

Writes submissions/<model>.csv and prints out-of-fold (OOF) QWK.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ID, SEED, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk, write_submission  # noqa: E402


def make_model(name):
    if name == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=SEED, verbose=-1)
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingRegressor
        return ExplainableBoostingRegressor(interactions=10, random_state=SEED)
    if name == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    raise ValueError(f"unknown model {name!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "ebm", "ridge"])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))

    oof = np.zeros(len(train))
    test_pred = np.zeros(len(test))
    for k, (tr, va) in enumerate(folds(y, args.folds)):
        model = make_model(args.model)
        model.fit(X.iloc[tr], y[tr])
        oof[va] = model.predict(X.iloc[va])
        test_pred += model.predict(X_test) / args.folds
        print(f"fold {k}: QWK (naive rounding) = {qwk(y[va], np.clip(np.rint(oof[va]), labels[0], labels[-1])):.4f}")

    naive = qwk(y, np.clip(np.rint(oof), labels[0], labels[-1]))
    thr = fit_thresholds(y, oof, labels)
    tuned = qwk(y, apply_thresholds(oof, thr, labels))
    print(f"OOF QWK  naive rounding: {naive:.4f}   tuned thresholds: {tuned:.4f}")
    print("thresholds:", np.round(thr, 3))

    path = write_submission(test[ID], apply_thresholds(test_pred, thr, labels), args.model)
    print("wrote", path)


if __name__ == "__main__":
    main()
