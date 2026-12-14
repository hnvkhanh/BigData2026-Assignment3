"""Results of the class and modelling experiments (E15-E28) for the dashboard. No plotting here.

    E15  src/research_questions.py  results/rq_*.csv               importance agreement, alcohol plateau, acid x sugar
    E16  src/class_analysis.py      results/class_*.csv            per-class profiles, boundaries, one-vs-rest
    E17  src/imbalance.py           results/imbalance*.csv         class weights, SMOTE, balanced / ordinal models
    E18  src/ordinal_losses.py      results/ordinal_losses*.csv    CORAL, distance-aware NLL, EMD vs MSE / CE
    E19  src/hierarchical.py        results/hierarchical*.csv      alcohol routing with feature-based class decisions
    E20  src/hierarchical_sulfur.py results/hierarchical_sulfur*.csv alcohol + total SO2 group routing
    E21  src/alcohol_interactions.py results/alcohol_interactions*.csv alcohol x pH / citric acid interactions
    E22  src/compare_original_data.py results/original_vs_competition_*.csv UCI red wine vs competition data
    E23  src/hierarchical_thresholds.py results/hierarchical_thresholds*.csv routers + group-specific cut points
    E24  src/specialist_56.py       results/specialist_56*.csv     class-5/6 specialist after the six-class model
    E25  src/class5_vs_rest.py      results/class5_vs_rest*.csv    binary class 5 vs the rest
    E26  src/single_tree_regressor.py results/single_tree_regressor_*.csv one interpretable regression tree
    E27  src/mlp_face.py            results/mlp_face_*.csv         Keras MLP explained with FACE (exact attributions)
    E28  src/mlp_no_alcohol.py      results/mlp_no_alcohol_*.csv   the E27 MLP without alcohol, FACE importance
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
    "hierarchical": ["hierarchical_summary.csv", "hierarchical_recall.csv", "hierarchical_stages.csv"],
    "hierarchical_sulfur": ["hierarchical_sulfur_summary.csv", "hierarchical_sulfur_recall.csv",
                            "hierarchical_sulfur_stages.csv"],
    "interactions": ["alcohol_interactions.csv", "alcohol_interactions_summary.csv"],
    "uci": ["original_vs_competition_summary.csv", "original_vs_competition_quality.csv",
            "original_vs_competition_features.csv", "original_vs_competition_quality_correlations.csv",
            "original_vs_competition_feature_correlations.csv"],
    "thresholds": ["hierarchical_thresholds.csv", "hierarchical_thresholds_summary.csv"],
    "specialist": ["specialist_56.csv", "specialist_56_summary.csv"],
    "class5": ["class5_vs_rest.csv", "class5_vs_rest_summary.csv"],
    "tree": ["single_tree_regressor_cv.csv", "single_tree_regressor_summary.csv",
             "single_tree_regressor_confusion_counts.csv", "single_tree_regressor_thresholds.csv",
             "single_tree_regressor_leaves.csv"],
    "face": ["mlp_face_summary.csv", "mlp_face_importance.csv", "mlp_face_alcohol.csv", "mlp_face_local.csv",
             "mlp_face_confusion_counts.csv"],
    "noalc": ["mlp_no_alcohol_summary.csv", "mlp_no_alcohol_importance.csv",
              "mlp_no_alcohol_confusion_counts.csv"],
}
SCRIPTS = {"classes": "src/class_analysis.py", "rq": "src/research_questions.py", "imbalance": "src/imbalance.py",
           "losses": "src/ordinal_losses.py", "hierarchical": "src/hierarchical.py",
           "hierarchical_sulfur": "src/hierarchical_sulfur.py", "interactions": "src/alcohol_interactions.py",
           "uci": "src/compare_original_data.py", "thresholds": "src/hierarchical_thresholds.py",
           "specialist": "src/specialist_56.py", "class5": "src/class5_vs_rest.py",
           "tree": "src/single_tree_regressor.py", "face": "src/mlp_face.py (TF 2.10 env, see its docstring)",
           "noalc": "src/mlp_no_alcohol.py (TF 2.10 env, see its docstring)"}
FACE_VARIANTS = {"repo": "Repository network (30-20-5)", "wide": "Wide network (64-64 + alcohol steps)"}
TREE_FIGURE = ROOT / "figures" / "single_tree_regressor.png"
# Public leaderboard scores (WRITEUP.md submission log) for the E26 comparison.
TREE_PUBLIC_LB = {"single decision tree": 0.4414, "lgbm_reg": 0.4409, "nnls ensemble": 0.4446}
PAIR_NAMES = {"pH": "pH", "citric_acid": "citric acid"}
THRESHOLD_NAMES = {"global_thresholds": "Global cut points (one score)",
                   "E19_router_thresholds": "E19 alcohol router + group cut points",
                   "E20_router_thresholds": "E20 alcohol / SO2 router + group cut points"}
SPECIALIST_NAMES = {"global_classifier": "Six-class LightGBM", "specialist_override": "+ class-5/6 specialist"}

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


def interaction_runs():
    """E21 per-seed QWK change vs the matching additive model, one row per (pair, variant, seed)."""
    r = read("alcohol_interactions.csv")
    base = r[r["variant"] == "additive"].set_index(["pair", "seed"])["qwk"]
    rows = r[r["variant"] != "additive"].copy()
    rows["vs_additive"] = rows["qwk"] - base.loc[list(zip(rows["pair"], rows["seed"]))].to_numpy()
    kind = {"interaction": "interaction allowed", "shuffled_control": "shuffled control"}
    rows["variant"] = [f"alcohol × {PAIR_NAMES[p]}: {kind[v]}" for p, v in zip(rows["pair"], rows["variant"])]
    return rows[["variant", "seed", "qwk", "vs_additive"]]


def tree_confusion():
    """E26 confusion counts as an int array plus the class labels."""
    c = read("single_tree_regressor_confusion_counts.csv", index_col=0)
    return c.to_numpy().astype(int), [int(q) for q in c.index]


def face_seed_runs():
    """E27 per-seed nested-CV QWK, one row per (network, seed)."""
    s = read("mlp_face_summary.csv")
    runs = s[s["model"].str.startswith("seed")].copy()
    runs["seed"] = runs["model"].str.split().str[1].astype(int)
    runs["name"] = runs["variant"].map(FACE_VARIANTS)
    return runs.rename(columns={"qwk_mean": "qwk"})[["name", "seed", "qwk"]]


def face_confusion():
    c = read("mlp_face_confusion_counts.csv", index_col=0)
    return c.to_numpy().astype(int), [int(q) for q in c.index]


def noalc_confusion():
    """E28 confusion counts as an int array plus the class labels."""
    c = read("mlp_no_alcohol_confusion_counts.csv", index_col=0)
    return c.to_numpy().astype(int), [int(q) for q in c.index]
