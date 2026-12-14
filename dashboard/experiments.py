"""Results of the class and modelling experiments (E15-E18) for the dashboard. No plotting here.

    E15  src/research_questions.py  results/rq_*.csv               importance agreement, alcohol plateau, acid x sugar
    E16  src/class_analysis.py      results/class_*.csv            per-class profiles, boundaries, one-vs-rest
    E17  src/imbalance.py           results/imbalance*.csv         class weights, SMOTE, balanced / ordinal models
    E18  src/ordinal_losses.py      results/ordinal_losses*.csv    CORAL, distance-aware NLL, EMD vs MSE / CE
"""
from functools import lru_cache

import pandas as pd

from eda import ROOT

RESULTS = ROOT / "results"

FILES = {
    "classes": ["class_profile.csv", "class_boundary_features.csv", "class_boundary_models.csv",
                "class_one_vs_rest.csv", "class_shap.csv", "class_alcohol_bands.csv"],
    "rq": ["rq_importance.csv", "rq_importance_agreement.csv", "rq_alcohol_bins.csv", "rq_alcohol_pdp.csv",
           "rq_alcohol_tests.csv", "rq_interactions.csv", "rq_acid_sugar_anova.csv", "rq_acid_sugar_models.csv"],
    "imbalance": ["imbalance.csv", "imbalance_summary.csv", "imbalance_recall.csv"],
    "losses": ["ordinal_losses.csv", "ordinal_losses_summary.csv", "ordinal_losses_lgbm.csv"],
}
SCRIPTS = {"classes": "src/class_analysis.py", "rq": "src/research_questions.py", "imbalance": "src/imbalance.py",
           "losses": "src/ordinal_losses.py"}

MEASURES = {"spearman": "Spearman ρ", "mutual_info": "Mutual information", "shap_share_pct": "TreeSHAP share",
            "ebm_share_pct": "EBM share", "perm_loss": "QWK lost, shuffled", "drop_loss": "QWK lost, left out",
            "clm_coef": "CLM coefficient"}
IMBALANCE_KIND = {  # what each E17 variant changes: the colour job of the trade-off chart
    "reg": "Unweighted model", "clf": "Unweighted model", "ordinal_fh": "Unweighted model",
    "reg_w_sqrt": "Reweighting / resampling", "reg_w_balanced": "Reweighting / resampling",
    "reg_smote": "Reweighting / resampling", "clf_balanced": "Reweighting / resampling",
    "ordinal_fh_balanced": "Reweighting / resampling",
    "clf_argmax": "Other decision rule", "clf_balanced_argmax": "Other decision rule",
    "reg_cuts_balanced_acc": "Other decision rule",
}
IMBALANCE_NAMES = {
    "reg": "LightGBM regression (baseline)", "clf": "LightGBM multiclass", "ordinal_fh": "Frank & Hall ordinal",
    "reg_w_sqrt": "Regression, √ class weights", "reg_w_balanced": "Regression, balanced weights",
    "reg_smote": "Regression, SMOTE", "clf_balanced": "Multiclass, balanced weights",
    "ordinal_fh_balanced": "Frank & Hall, balanced", "clf_argmax": "Multiclass, most likely class",
    "clf_balanced_argmax": "Multiclass balanced, most likely class",
    "reg_cuts_balanced_acc": "Regression, cuts for balanced accuracy",
}
LOSS_NAMES = {"mse": "MSE", "ce": "Cross-entropy", "coral": "CORAL", "sord_0.5": "Distance-aware NLL, t = 0.5",
              "sord_1": "Distance-aware NLL, t = 1", "emd": "EMD (squared)", "emd_ce": "EMD + 0.5 cross-entropy"}


def available(part):
    return all((RESULTS / f).exists() for f in FILES[part])


@lru_cache(maxsize=None)
def read(name, **kw):
    return pd.read_csv(RESULTS / name, **kw)


def importance():
    imp = read("rq_importance.csv", index_col=0)
    ranks = imp[list(MEASURES)].abs().rank(ascending=False)
    return imp, ranks


def agreement():
    return read("rq_importance_agreement.csv", index_col=0)


def imbalance_summary():
    s = read("imbalance_summary.csv", index_col=0).copy()
    s["name"] = [IMBALANCE_NAMES.get(v, v) for v in s.index]
    s["kind"] = [IMBALANCE_KIND.get(v, "Other decision rule") for v in s.index]
    return s


def losses_summary():
    s = read("ordinal_losses_summary.csv", index_col=0).copy()
    s["name"] = [LOSS_NAMES.get(v, v) for v in s.index]
    return s
