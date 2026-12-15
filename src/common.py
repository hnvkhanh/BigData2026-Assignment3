"""Shared helpers: data loading, the competition metric, threshold rounding, CV, submission writing."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBMISSIONS = ROOT / "submissions"

TARGET = "quality"
ID = "id"
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
    "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
]
SEED = 42

# Mean quality jumps by about +0.35 at each of these whole-number alcohol levels and is flat in between (WRITEUP
# E08, E11). Above 13% there are too few wines (43 in train) for another step.
ALC_STEPS = (10, 11, 12)
STEP_NAMES = [f"alcohol >= {t}" for t in ALC_STEPS]


def alcohol_steps(X):
    """0/1 indicators alcohol >= 10, >= 11, >= 12, shape (n, 3). As linear terms, each coefficient is a jump."""
    a = np.asarray(X["alcohol"], dtype=float)
    return np.column_stack([a >= t for t in ALC_STEPS]).astype(np.float32)


def with_alcohol_band(X):
    """Add `alcohol band` = floor(alcohol), so an additive model can fit the step effect as one shape function."""
    X = X.copy()
    X["alcohol band"] = np.floor(X["alcohol"])
    return X


def load_data():
    """Return (train, test) DataFrames; the target is cast to int."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    train[TARGET] = train[TARGET].astype(int)
    return train, test


def qwk(y_true, y_pred):
    """Quadratic weighted kappa, the competition metric."""
    return cohen_kappa_score(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), weights="quadratic")


# ---------------------------------------------------------------- regression -> class rounding
def apply_thresholds(pred, thresholds, labels):
    """Map continuous predictions to class labels using sorted cut points between consecutive labels."""
    return np.asarray(labels)[np.searchsorted(np.sort(thresholds), pred)]


def qwk_fast(y_codes, p_codes, k):
    """QWK for integer codes 0..k-1 (same value as `qwk`, much faster; used inside optimisers)."""
    O = np.bincount(y_codes * k + p_codes, minlength=k * k).reshape(k, k).astype(float)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1.0 - (W * O).sum() / (W * E).sum()


def fit_thresholds(y_true, pred, labels):
    """Find cut points that maximise QWK on (y_true, pred).

    Starts from the prediction quantiles that reproduce the training class frequencies, so it works for any
    monotone score scale (regression output, expected class, transformed ordinal-forest scores)."""
    labels = np.asarray(sorted(labels))
    k = len(labels)
    y_codes = np.searchsorted(labels, np.asarray(y_true))
    cum = np.cumsum(np.bincount(y_codes, minlength=k))[:-1] / len(y_codes)
    init = np.quantile(pred, cum)

    def loss(t):
        return -qwk_fast(y_codes, np.searchsorted(np.sort(t), pred), k)

    best = init
    for _ in range(3):  # restarts: the objective is a step function, so Nelder-Mead stalls easily
        res = minimize(loss, best, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-7})
        if res.fun >= loss(best) - 1e-9:
            break
        best = res.x
    return np.sort(best)


def fit_thresholds_cd(y_true, pred, labels, n_grid=800, max_passes=10):
    """`fit_thresholds`, then exact coordinate descent: each cut point in turn is moved to the best candidate between
    its neighbours, until no move helps. Never worse than `fit_thresholds` on (y_true, pred).

    Candidates are the midpoints between consecutive distinct scores (on an `n_grid` quantile grid when the scores
    are continuous). Nelder-Mead alone gets stuck on step-function scores (a tree's few leaf values): QWK is flat
    between leaf values, so a cut point is never pushed past one. In the E38 protocol this left the alcohol tree's
    12-12.65 % leaf in class 7 in most folds, while the best cut on the same inner OOF scores puts it in 8 (E52)."""
    labels = np.asarray(sorted(labels))
    k = len(labels)
    y_codes = np.searchsorted(labels, np.asarray(y_true))
    pred = np.asarray(pred, dtype=float)
    u = np.unique(pred)
    if len(u) > n_grid:
        u = np.unique(np.quantile(pred, np.linspace(0, 1, n_grid + 1)))
    cand = (u[:-1] + u[1:]) / 2
    t = fit_thresholds(y_true, pred, labels).copy()

    def score(t):
        return qwk_fast(y_codes, np.searchsorted(t, pred), k)

    best = score(t)
    for _ in range(max_passes):
        improved = False
        for j in range(k - 1):
            lo = t[j - 1] if j > 0 else -np.inf
            hi = t[j + 1] if j < k - 2 else np.inf
            for c in cand[(cand >= lo) & (cand <= hi)]:
                trial = t.copy()
                trial[j] = c
                q = score(trial)
                if q > best + 1e-12:
                    best, t, improved = q, trial, True
        if not improved:
            break
    return t


# ---------------------------------------------------------------- CV
def folds(y, n_splits=5, seed=SEED):
    """Stratified K-fold indices on the ordinal target."""
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def write_submission(test_ids, preds, name):
    """Write submissions/<name>.csv in the required `id,quality` format."""
    SUBMISSIONS.mkdir(exist_ok=True)
    path = SUBMISSIONS / f"{name}.csv"
    pd.DataFrame({ID: test_ids, TARGET: np.asarray(preds).astype(int)}).to_csv(path, index=False)
    return path
