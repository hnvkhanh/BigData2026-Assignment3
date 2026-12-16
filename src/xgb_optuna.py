"""E65: GPU XGBoost regression + optimised class cut points + Optuna hyperparameter search.

The recipe of the PS S3E5 (wine quality) 1st place solution, "Single model (RAPIDS XGBoost)": an XGBRegressor on the
quality score, cut points fitted to maximise QWK, hyperparameters tuned by Optuna. Here the model runs on the GPU
(`--gpu`, `device="cuda"`; the default is CPU, which is faster at this size); cuDF is not needed on 15k rows (and RAPIDS does not run natively on Windows).

Protocol (same as E64, so the numbers are comparable): outer 5-fold StratifiedKFold with seeds 2026 and 2027 (10 outer
folds). In each outer training set an Optuna TPE study (N_TRIALS trials) maximises the inner 4-fold OOF QWK, with cut
points from `fit_thresholds_cd`. The best trial is refitted on the outer training set and scored on the held-out fold with
the inner cut points. That outer score is the honest "tune, then predict" number. The E06 LightGBM setting is scored on
the same folds as the reference.

Usage: python src/xgb_optuna.py [--trials=60] [--gpu]   (nested search; results/xgb_optuna_{folds,trials}.csv)
       python src/xgb_optuna.py --final    (one study on the standard 5 folds -> submissions/xgb_optuna.csv)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
N_TRIALS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--trials=")), 60))
N_GPUS = 2
USE_GPU = "--gpu" in sys.argv  # off by default: on 15k rows a CUDA fit is ~5x slower than a CPU one (1.1 s vs 0.23 s)
warnings.filterwarnings("ignore", category=UserWarning)


def space(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 2000, log=True),
        learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 300, log=True),
        subsample=trial.suggest_float("subsample", 0.4, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        gamma=trial.suggest_float("gamma", 1e-3, 5, log=True),
    )


def model(p, gpu=0, seed=42):
    dev = dict(device=f"cuda:{gpu}") if USE_GPU else dict(device="cpu", n_jobs=2)
    return XGBRegressor(**p, objective="reg:squarederror", tree_method="hist", random_state=seed, verbosity=0, **dev)


def oof_score(p, X, y, splits, gpu, labels, seed=42):
    s = np.zeros(len(y))
    for i, j in splits:
        s[j] = model(p, gpu, seed).fit(X[i], y[i]).predict(X[j])
    thr = fit_thresholds_cd(y, s, labels)
    return qwk(y, apply_thresholds(s, thr, labels)), thr, s


def study(X, y, splits, gpu, labels, n_trials, seed):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(lambda t: oof_score(space(t), X, y, splits, gpu, labels)[0], n_trials=n_trials)
    return st


def outer_job(o, tr, va, X, y, labels):
    gpu = o % N_GPUS
    Xtr, ytr = X[tr], y[tr]
    inner = list(StratifiedKFold(4, shuffle=True, random_state=0).split(Xtr, ytr))
    t0 = time.time()
    st = study(Xtr, ytr, inner, gpu, labels, N_TRIALS, seed=o)
    _, thr, _ = oof_score(st.best_params, Xtr, ytr, inner, gpu, labels)
    outer = qwk(y[va], apply_thresholds(model(st.best_params, gpu).fit(Xtr, ytr).predict(X[va]), thr, labels))
    # reference: E06 LightGBM on the same outer fold, same protocol
    from base_models import LGBM_BASE
    from lightgbm import LGBMRegressor
    e06 = dict(LGBM_BASE, learning_rate=0.01, n_estimators=800, num_leaves=7, min_child_samples=100, subsample=0.7,
               subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=4)
    s = np.zeros(len(ytr))
    for i, j in inner:
        s[j] = LGBMRegressor(**e06).fit(Xtr[i], ytr[i]).predict(Xtr[j])
    thr_l = fit_thresholds_cd(ytr, s, labels)
    lgbm = qwk(y[va], apply_thresholds(LGBMRegressor(**e06).fit(Xtr, ytr).predict(X[va]), thr_l, labels))
    trials = st.trials_dataframe(attrs=("number", "value", "params")).assign(outer_fold=o)
    print(f"outer {o}: inner {st.best_value:.4f}  outer {outer:.4f}  E06 {lgbm:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return dict(outer_fold=o, inner_qwk=st.best_value, xgb_qwk=outer, e06_lgbm_qwk=lgbm, **st.best_params), trials


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES].to_numpy(np.float32), train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outers = [(tr, va) for seed in (2026, 2027) for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
    res = Parallel(n_jobs=4 if USE_GPU else 10)(delayed(outer_job)(o, tr, va, X, y, labels) for o, (tr, va) in enumerate(outers))
    folds = pd.DataFrame([r[0] for r in res])
    pd.concat([r[1] for r in res]).to_csv(RESULTS / "xgb_optuna_trials.csv", index=False, float_format="%.5f")
    folds.to_csv(RESULTS / "xgb_optuna_folds.csv", index=False, float_format="%.5f")
    d = folds.xgb_qwk - folds.e06_lgbm_qwk
    pd.set_option("display.width", 250)
    print(folds.round(4).to_string(index=False))
    print(f"\n{N_TRIALS} trials x {len(outers)} outer folds in {time.time() - t0:.0f}s")
    print(f"XGBoost + Optuna (nested): {folds.xgb_qwk.mean():.4f} +/- {folds.xgb_qwk.std():.4f}")
    print(f"E06 LightGBM, same folds:  {folds.e06_lgbm_qwk.mean():.4f} +/- {folds.e06_lgbm_qwk.std():.4f}")
    print(f"difference: {d.mean():+.4f} +/- {d.std():.4f} ({(d > 0).sum()} better, {(d < 0).sum()} worse)")
    print(f"mean inner (optimistic) QWK: {folds.inner_qwk.mean():.4f}")


def final(n_trials=150, seeds=(42, 0, 1)):
    """One study on the standard 5 folds (common.folds), then the best setting, seed-bagged: OOF scores give the cut
    points, the same seeds refitted on all of train give the test score. Refuses to overwrite."""
    from common import SUBMISSIONS, folds, write_submission
    train, test = load_data()
    X, y, Xt = train[FEATURES].to_numpy(np.float32), train[TARGET].to_numpy(), test[FEATURES].to_numpy(np.float32)
    labels = np.sort(np.unique(y))
    base = folds(y)
    st = study(X, y, base, 0, labels, n_trials, seed=0)
    p = st.best_params
    print("best params:", p, "study OOF QWK (optimistic):", round(st.best_value, 4))
    oof = np.mean([oof_score(p, X, y, base, 0, labels, sd)[2] for sd in seeds], axis=0)
    thr = fit_thresholds_cd(y, oof, labels)
    print("seed-bagged OOF QWK (optimistic):", round(qwk(y, apply_thresholds(oof, thr, labels)), 4))
    print("cut points:", np.round(np.sort(thr), 3))
    test_score = np.mean([model(p, 0, sd).fit(X, y).predict(Xt) for sd in seeds], axis=0)
    pred = apply_thresholds(test_score, thr, labels)
    pd.DataFrame([dict(**p, study_oof_qwk=st.best_value)]).to_csv(RESULTS / "xgb_optuna_final_params.csv", index=False)
    path = SUBMISSIONS / "xgb_optuna.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    write_submission(test["id"], pred, "xgb_optuna")
    print("wrote", path, dict(zip(*np.unique(pred, return_counts=True))))


if __name__ == "__main__":
    final() if "--final" in sys.argv else main()
