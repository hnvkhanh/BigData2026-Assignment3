"""Base learners for the ensemble, following Buczak, Horn & Pauly (2025), "Old but Gold or New and Shiny?
Comparing Tree Ensembles for Ordinal Prediction with a Classic Parametric Approach", J. Classification 42:364-390.

Each model is run with the same 5-fold CV. Its out-of-fold (OOF) and fold-averaged test predictions are saved
to oof/<name>.npz:
    oof_score, test_score   continuous score (regression output, or the expected class for probabilistic models)
    oof_proba, test_proba   class probabilities over LABELS (only for probabilistic models)

Models (paper name in brackets):
    clm        proportional odds model, logit link, on standardised log features            [CLM]
    rf_clf     random forest classifier                                                       [RF]
    naive_of   random forest regression on the default scores 1..k                            [naive OF]
    of_qwk     random forest regression on optimised scores: inner class borders in (0, 1) are
               searched with Nelder-Mead on out-of-bag QWK (the paper uses balanced Youden's J and
               suggests weighted kappa as future work); scores = Phi^-1(interval midpoints)  [OSOA]
    rfsp       k-1 binary random forests for P(Y >= r), combined into class probabilities     [RFSp]
    lgbm_sp    the RFSp construction with LightGBM binary classifiers (boosted variant)
    lgbm_reg   LightGBM regression on the integer label
    lgbm_clf   LightGBM multiclass
    ebm        Explainable Boosting Machine regression (glass box)
    cat_reg    CatBoost regression (oblivious trees; explained with SHAP in src/explain_shap.py)
    clm_steps  clm + 0/1 indicators alcohol >= 10, 11, 12 (the step effect a linear model cannot fit)
    ebm_band   ebm + `alcohol band` = floor(alcohol) as an extra feature

Usage:  python src/base_models.py                      # every model not yet cached in oof/
        python src/base_models.py --models clm rfsp --force
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, SEED, TARGET, alcohol_steps, folds, load_data, qwk, with_alcohol_band  # noqa: E402

OOF_DIR = ROOT / "oof"
LOG_FEATURES = ["residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "sulphates"]
N_JOBS = -1


# ---------------------------------------------------------------- helpers
def expected_class(proba, labels):
    return proba @ np.asarray(labels, dtype=float)


def cumulative_to_proba(p_ge):
    """p_ge[:, j] = P(Y >= labels[j+1]) for j = 0..k-2  ->  (n, k) class probabilities.

    The binary models are fitted independently, so the cumulative curve is made monotone first."""
    p_ge = np.minimum.accumulate(np.clip(p_ge, 0, 1), axis=1)
    upper = np.hstack([np.ones((len(p_ge), 1)), p_ge])  # P(Y >= label_j)
    lower = np.hstack([p_ge, np.zeros((len(p_ge), 1))])  # P(Y >= label_{j+1})
    return upper - lower


def log_features(X):
    X = X.copy()
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c])
    return X


# ---------------------------------------------------------------- models
# Each fit_predict(X_tr, y_tr, X_list, labels) returns a list of (score, proba_or_None), one per X in X_list.

def clm_design(sc, X, steps):
    """Standardised log features; with steps, plus the 0/1 alcohol step indicators (not standardised, so each
    coefficient is the jump in log-odds at that alcohol level)."""
    Z = sc.transform(log_features(X))
    return np.hstack([Z, alcohol_steps(X)]) if steps else Z


def fit_clm_model(X_tr, y_tr, labels, steps=False, maxiter=2000):
    from sklearn.preprocessing import StandardScaler
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    sc = StandardScaler().fit(log_features(X_tr))
    codes = np.searchsorted(labels, y_tr)
    res = OrderedModel(codes, clm_design(sc, X_tr, steps), distr="logit").fit(method="bfgs", maxiter=maxiter, disp=False)
    return sc, res


def make_fit_clm(steps):
    def fit(X_tr, y_tr, X_list, labels):
        sc, res = fit_clm_model(X_tr, y_tr, labels, steps)
        return [(expected_class(p := res.predict(clm_design(sc, X, steps)), labels), p) for X in X_list]
    return fit


def rf_params(**kw):
    return dict(n_estimators=500, min_samples_leaf=20, max_features=0.33, n_jobs=N_JOBS, random_state=SEED) | kw


def fit_rf_clf(X_tr, y_tr, X_list, labels):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(**rf_params()).fit(X_tr, y_tr)
    return [(expected_class(p := m.predict_proba(X), labels), p) for X in X_list]


def fit_naive_of(X_tr, y_tr, X_list, labels):
    from sklearn.ensemble import RandomForestRegressor
    scores = np.arange(1, len(labels) + 1, dtype=float)  # default scores 1..k
    m = RandomForestRegressor(**rf_params()).fit(X_tr, scores[np.searchsorted(labels, y_tr)])
    return [(m.predict(X), None) for X in X_list]


def borders_to_scores(inner):
    """Inner borders b_2..b_k in (0, 1) -> transformed scores Phi^-1(midpoints) and transformed borders."""
    b = np.concatenate([[0.0], inner, [1.0]])
    mids = (b[:-1] + b[1:]) / 2
    return norm.ppf(mids), norm.ppf(np.clip(b, 1e-9, 1 - 1e-9))


def optimise_of_borders(X, y, labels, max_eval=80):
    """OSOA (Algorithm 1 of the paper) with out-of-bag QWK as the objective."""
    from sklearn.ensemble import RandomForestRegressor
    k = len(labels)
    codes = np.searchsorted(labels, y)
    history = []

    def evaluate(inner):
        if np.any(inner <= 0) or np.any(inner >= 1) or np.any(np.diff(inner) <= 1e-3):
            return 1.0  # unsorted or out-of-bounds borders: penalised
        s, tb = borders_to_scores(inner)
        m = RandomForestRegressor(**rf_params(n_estimators=150, oob_score=True)).fit(X, s[codes])
        pred_codes = np.clip(np.searchsorted(tb[1:-1], m.oob_prediction_), 0, k - 1)
        score = qwk(y, labels[pred_codes])
        history.append(score)
        return -score

    start = np.arange(1, k) / k  # equally wide intervals, as in the paper
    res = minimize(evaluate, start, method="Nelder-Mead",
                   options={"maxfev": max_eval, "xatol": 1e-3, "fatol": 1e-4})
    print(f"  OSOA: start QWK {history[0]:.4f} -> best {-res.fun:.4f} after {len(history)} forests")
    return np.sort(res.x)


def make_fit_of_qwk(inner):
    def fit(X_tr, y_tr, X_list, labels):
        from sklearn.ensemble import RandomForestRegressor
        s, _ = borders_to_scores(inner)
        m = RandomForestRegressor(**rf_params()).fit(X_tr, s[np.searchsorted(labels, y_tr)])
        return [(m.predict(X), None) for X in X_list]
    return fit


def make_fit_sp(binary_factory):
    """RFSp (Tutz, 2021): one binary model per split 'Y >= labels[r]', r = 1..k-1."""
    def fit(X_tr, y_tr, X_list, labels):
        p_ge = [np.zeros((len(X), len(labels) - 1)) for X in X_list]
        for j, cut in enumerate(labels[1:]):
            m = binary_factory().fit(X_tr, (y_tr >= cut).astype(int))
            for i, X in enumerate(X_list):
                p_ge[i][:, j] = m.predict_proba(X)[:, 1]
        return [(expected_class(p := cumulative_to_proba(pg), labels), p) for pg in p_ge]
    return fit


def rf_binary():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(**rf_params())


# Heavily regularised: the labels are very noisy, and shallow trees with large leaves gave ~+0.01 QWK over
# num_leaves=15 / min_child_samples=40 in a sweep.
LGBM_BASE = dict(learning_rate=0.01, num_leaves=7, min_child_samples=100, subsample=0.7, subsample_freq=1,
                 colsample_bytree=0.7, reg_lambda=5.0, random_state=SEED, verbose=-1)


def lgbm_binary():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=800, **LGBM_BASE)


def fit_lgbm_reg(X_tr, y_tr, X_list, labels):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X_tr, y_tr)
    return [(m.predict(X), None) for X in X_list]


def fit_lgbm_clf(X_tr, y_tr, X_list, labels):
    from lightgbm import LGBMClassifier
    m = LGBMClassifier(n_estimators=600, **LGBM_BASE).fit(X_tr, np.searchsorted(labels, y_tr))
    return [(expected_class(p := m.predict_proba(X), labels), p) for X in X_list]


# Chosen by a sweep (WRITEUP E08): defaults (depth 6, l2 3, 1000 trees) overfit the noisy labels.
CAT_PARAMS = dict(depth=5, l2_leaf_reg=20, learning_rate=0.03, iterations=600, random_seed=SEED, verbose=0,
                  thread_count=-1, allow_writing_files=False)


def make_cat_reg():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**CAT_PARAMS)


def fit_cat_reg(X_tr, y_tr, X_list, labels):
    m = make_cat_reg().fit(X_tr, y_tr)
    return [(m.predict(X), None) for X in X_list]


def make_ebm():
    from interpret.glassbox import ExplainableBoostingRegressor
    return ExplainableBoostingRegressor(interactions=10, random_state=SEED, n_jobs=N_JOBS)


def make_fit_ebm(band):
    prep = with_alcohol_band if band else (lambda X: X)

    def fit(X_tr, y_tr, X_list, labels):
        m = make_ebm().fit(prep(X_tr), y_tr)
        return [(m.predict(prep(X)), None) for X in X_list]
    return fit


# ---------------------------------------------------------------- CV driver
def run_cv(name, fit, X, y, X_test, labels, n_splits=5):
    n, k = len(X), len(labels)
    oof_score, test_score = np.zeros(n), np.zeros(len(X_test))
    oof_proba, test_proba = np.zeros((n, k)), np.zeros((len(X_test), k))
    has_proba = True
    t0 = time.time()
    for tr, va in folds(y, n_splits):
        (s_va, p_va), (s_te, p_te) = fit(X.iloc[tr], y[tr], [X.iloc[va], X_test], labels)
        oof_score[va] = s_va
        test_score += s_te / n_splits
        if p_va is None:
            has_proba = False
        else:
            oof_proba[va] = p_va
            test_proba += p_te / n_splits
    out = dict(oof_score=oof_score, test_score=test_score)
    if has_proba:
        out |= dict(oof_proba=oof_proba, test_proba=test_proba)
    OOF_DIR.mkdir(exist_ok=True)
    np.savez(OOF_DIR / f"{name}.npz", **out)
    print(f"{name:10s} done in {time.time() - t0:6.1f}s")


def main():
    all_models = ["clm", "rf_clf", "naive_of", "of_qwk", "rfsp", "lgbm_sp", "lgbm_reg", "lgbm_clf", "ebm", "cat_reg",
                  "clm_steps", "ebm_band"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=all_models, choices=all_models)
    ap.add_argument("--force", action="store_true", help="recompute models already cached in oof/")
    args = ap.parse_args()

    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))

    fits = dict(clm=make_fit_clm(False), rf_clf=fit_rf_clf, naive_of=fit_naive_of, rfsp=make_fit_sp(rf_binary),
                lgbm_sp=make_fit_sp(lgbm_binary), lgbm_reg=fit_lgbm_reg, lgbm_clf=fit_lgbm_clf,
                ebm=make_fit_ebm(False), cat_reg=fit_cat_reg, clm_steps=make_fit_clm(True), ebm_band=make_fit_ebm(True))
    for name in args.models:
        if (OOF_DIR / f"{name}.npz").exists() and not args.force:
            print(f"{name:10s} cached, skipping")
            continue
        if name == "of_qwk":
            # Borders are chosen once on the full training set via out-of-bag error (as in the paper), then the
            # forest is refitted per fold with those fixed scores.
            border_file = OOF_DIR / "of_qwk_borders.json"
            OOF_DIR.mkdir(exist_ok=True)
            inner = optimise_of_borders(X, y, labels)
            border_file.write_text(json.dumps({"inner_borders": inner.tolist(),
                                               "scores": borders_to_scores(inner)[0].tolist()}, indent=2))
            print("  borders:", np.round(inner, 3), " scores:", np.round(borders_to_scores(inner)[0], 3))
            fits["of_qwk"] = make_fit_of_qwk(inner)
        run_cv(name, fits[name], X, y, X_test, labels)


if __name__ == "__main__":
    main()
