"""Model results for the dashboard: the leaderboard, the score-driver experiments (src/score_drivers.py) and error
analysis of each model's out-of-fold predictions (oof/*.npz). No plotting here.

Error analysis uses the nested protocol of src/ensemble.py: each row's class comes from cut points fitted on the
other 4/5 of the rows (outer StratifiedKFold, seed 2026), so the confusion matrix matches the nested-CV QWK.
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from eda import CLASSES, ROOT, TARGET, frames
from common import apply_thresholds, fit_thresholds, qwk  # noqa: E402  (src/ is on sys.path via eda)

RESULTS = ROOT / "results"
OOF = ROOT / "oof"

# Public leaderboard scores of the submitted files (WRITEUP.md, submission log).
PUBLIC_LB = {"nnls": 0.4446, "single:lgbm_reg": 0.4409}

NAMES = {
    "lgbm_reg": "LightGBM regression", "lgbm_sp": "LightGBM, k−1 binary models", "lgbm_clf": "LightGBM multiclass",
    "cat_reg": "CatBoost regression", "rf_clf": "Random forest classifier", "naive_of": "Random forest regression",
    "rfsp": "Random forest, k−1 binary models", "of_qwk": "Ordinal forest, QWK-optimised scores",
    "clm": "Proportional-odds model (CLM)", "clm_steps": "CLM + alcohol steps", "ebm": "EBM",
    "ebm_band": "EBM + alcohol band", "ontram_si_ls": "ONTRAM linear", "ontram_gam": "ONTRAM GAM",
    "ontram_gam_steps": "ONTRAM GAM + steps", "ontram_hybrid": "ONTRAM hybrid",
    "ontram_hybrid_steps": "ONTRAM hybrid + steps", "ontram_si_cs": "ONTRAM neural shift",
    "ontram_ci": "ONTRAM complex intercept", "mcc": "Neural net, cross-entropy",
    "hill": "Ensemble: greedy selection", "nnls": "Ensemble: NNLS stacking", "avg": "Ensemble: mean",
    "tutz": "Ensemble: Tutz joint", "stack_lr": "Ensemble: logistic stacking",
    "tutz_argmax": "Ensemble: Tutz, most probable class",
    "mlp_face": "Keras MLP 30-20-5 (E27, FACE)", "mlp_face_wide": "Keras MLP 64-64 + steps (E27, FACE)",
    "mlp_no_alcohol": "Keras MLP 64-64, no alcohol (E28)",
}
GLASS_BOX = {"clm", "clm_steps", "ebm", "ebm_band", "ontram_si_ls", "ontram_gam", "ontram_gam_steps", "ontram_hybrid",
             "ontram_hybrid_steps"}
FAMILIES = ["Interpretable by design", "Black box (trees, neural nets)", "Ensemble of models"]


def family(method):
    if not method.startswith("single:"):
        return FAMILIES[2]
    return FAMILIES[0] if method.split(":", 1)[1] in GLASS_BOX else FAMILIES[1]


def label(method):
    key = method.split(":", 1)[-1]
    return f"{NAMES.get(key, key)} ({key})"


def available():
    """True when src/score_drivers.py has been run."""
    return all((RESULTS / f).exists() for f in
               ("score_drivers.csv", "score_forward.csv", "score_variants.csv", "score_ceiling.json"))


# ------------------------------------------------------------------------------------------------ leaderboard
@lru_cache(maxsize=1)
def leaderboard():
    lb = pd.read_csv(RESULTS / "ensemble_cv_all.csv")
    proba = pd.read_csv(RESULTS / "proba_scores.csv").set_index("model")
    key = lb["method"].str.split(":").str[-1]
    lb["label"] = lb["method"].map(label)
    lb["family"] = lb["method"].map(family)
    lb["nll"] = key.map(proba["nll"])
    lb["public_lb"] = lb["method"].map(PUBLIC_LB)
    return lb.sort_values("qwk_mean").reset_index(drop=True)


@lru_cache(maxsize=1)
def drivers():
    return pd.read_csv(RESULTS / "score_drivers.csv")


@lru_cache(maxsize=1)
def forward():
    return pd.read_csv(RESULTS / "score_forward.csv")


@lru_cache(maxsize=1)
def variants():
    return pd.read_csv(RESULTS / "score_variants.csv")


@lru_cache(maxsize=1)
def ceiling():
    return json.loads((RESULTS / "score_ceiling.json").read_text())


# ------------------------------------------------------------------------------------------------ error analysis
def oof_models():
    """Models with saved OOF predictions, best nested-CV QWK first."""
    lb = leaderboard().set_index("method")["qwk_mean"]
    names = [p.stem for p in OOF.glob("*.npz")]
    return sorted(names, key=lambda m: -lb.get(f"single:{m}", 0))


@lru_cache(maxsize=32)
def nested_predictions(model):
    """(score, predicted class, cut points per outer fold) with the nested protocol of ensemble.py."""
    train, _ = frames()
    y = train[TARGET].to_numpy()
    labels = np.array(CLASSES)
    score = np.load(OOF / f"{model}.npz")["oof_score"]
    pred = np.zeros(len(y), dtype=int)
    cuts = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y):
        thr = fit_thresholds(y[tr], score[tr], labels)
        pred[va] = apply_thresholds(score[va], thr, labels)
        cuts.append(thr)
    return score, pred, np.array(cuts)


@lru_cache(maxsize=32)
def error_analysis(model):
    train, _ = frames()
    y = train[TARGET].to_numpy()
    score, pred, cuts = nested_predictions(model)
    k = len(CLASSES)
    yc, pc = y - CLASSES[0], pred - CLASSES[0]
    O = np.bincount(yc * k + pc, minlength=k * k).reshape(k, k).astype(float)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    penalty = (W * O).sum(1)  # weighted disagreement contributed by each true class

    by_class = pd.DataFrame({
        "quality": CLASSES, "wines": O.sum(1).astype(int), "predicted": O.sum(0).astype(int),
        "share_wines": O.sum(1) / O.sum(), "share_predicted": O.sum(0) / O.sum(),
        "share_penalty": penalty / penalty.sum(), "recall": np.diag(O) / O.sum(1),
        "within_one": [O[i, max(0, i - 1):i + 2].sum() / O[i].sum() for i in range(k)],
        "mean_score": [score[y == c].mean() for c in CLASSES],
        "q1": [np.quantile(score[y == c], 0.25) for c in CLASSES],
        "median": [np.median(score[y == c]) for c in CLASSES],
        "q3": [np.quantile(score[y == c], 0.75) for c in CLASSES],
        "p05": [np.quantile(score[y == c], 0.05) for c in CLASSES],
        "p95": [np.quantile(score[y == c], 0.95) for c in CLASSES],
    })
    return {
        "confusion": O.astype(int), "by_class": by_class, "cuts": cuts.mean(0),
        "qwk": float(1 - (W * O).sum() / (W * E).sum()), "accuracy": float(np.trace(O) / O.sum()),
        "within_one": float(sum(O[i, max(0, i - 1):i + 2].sum() for i in range(k)) / O.sum()),
        "score_range": (float(np.quantile(score, 0.01)), float(np.quantile(score, 0.99))),
        "qwk_check": float(qwk(y, pred)),
    }
