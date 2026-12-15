# Assignment 3: Explainable Wine Quality Prediction

Kaggle: https://www.kaggle.com/competitions/nycu-big-data-2026-fall-assignment-3 (closes 2026-12-22 15:55 UTC)

The task is to predict `quality` (an ordinal integer) from 11 physicochemical features, using a model that is
explainable either intrinsically or post hoc. The metric is quadratic weighted kappa (QWK).

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
# data (needs ~/.kaggle credentials; `six` is missing from the kaggle CLI's own dependencies)
uvx --with six kaggle competitions download -c nycu-big-data-2026-fall-assignment-3 -p data
cd data && unzip -o *.zip && rm *.zip
```

## Data

- `data/train.csv`: 15,000 rows with columns `id`, the 11 features and `quality`. Quality is stored as a
  float (e.g. `7.0`); `load_data()` casts it to int.
- `data/test.csv`: 10,000 rows (ids 15000-24999).
- The submission header is **`id,quality`** (lowercase `id`).
- Train has classes 3-8: 3: 87, 4: 459, 5: 6307, 6: 6059, 7: 1884, 8: 204. There are no missing values.
- The data is synthetic, generated from the red-wine part of UCI Wine Quality. Alcohol is by far the strongest
  single signal (Spearman 0.39). In the original data volatile acidity is strongly correlated with quality,
  but here its correlation is about 0. The official UCI red-wine CSV is downloaded to
  `data/uci_original/winequality-red.csv` for comparison only; it is not included in competition model training.

Compare the original and competition data (writes descriptive CSVs under `results/`). `data/` is gitignored, so
download the UCI archive first:

```bash
curl -L -o data/uci-wine-quality.zip https://archive.ics.uci.edu/static/public/186/wine+quality.zip
unzip -o data/uci-wine-quality.zip -d data/uci_original
.venv/Scripts/python src/compare_original_data.py
```

## Layout

```
src/common.py       load_data, qwk, threshold fitting (regression -> classes), stratified folds, write_submission,
                    alcohol step indicators / alcohol band features
src/train.py        single-model 5-fold CV baseline: --model {lgbm, ebm, ridge}
src/base_models.py  12 base learners -> oof/<name>.npz (OOF + test predictions)
src/ensemble.py     combiners over oof/, scored by nested CV -> results/ensemble_cv[_tag].csv, submissions/ens_*.csv
src/ontram.py       ONTRAM ordinal neural networks (Kook et al. 2022): CV, --report (NLL/RPS), --interpret
src/explain_shap.py TreeSHAP for CatBoost / LightGBM regression -> figures/shap_<model>/, results/shap_importance_<model>.csv
src/explain_ebm.py  EBM shape functions vs LightGBM SHAP -> figures/ebm[_band]/, results/ebm[_band]_{terms,vs_shap}.csv
src/score_drivers.py which features the QWK score depends on (LightGBM refits, nested CV) -> results/score_*.csv/json
src/two_stage.py    E14: other 10 features first, then alcohol (stacked) vs an additive LightGBM -> results/two_stage*.csv
src/research_questions.py  E15: importance agreement, alcohol plateau, acidity x sugar interaction -> results/rq_*.csv
src/alcohol_interactions.py E21: focused alcohol x pH / citric-acid tests -> results/alcohol_interactions*.csv
src/compare_original_data.py Compare the original UCI red-wine data with competition train/test -> results/original_vs_competition*.csv
src/class_analysis.py      E16: per-class profiles, adjacent-class boundary models, one-vs-rest -> results/class_*.csv
src/class5_vs_rest.py      E25: binary class-5-vs-rest LightGBM with an out-of-fold class-distribution table
src/single_tree_regressor.py E26: one tuned DecisionTreeRegressor vs LightGBM, with QWK thresholds -> results/single_tree_regressor_*.csv, submissions/single_tree.csv
src/imbalance.py           E17: class weights, SMOTE, balanced / ordinal classifiers vs lgbm_reg -> results/imbalance*.csv
src/ordinal_losses.py      E18: CORAL, distance-aware NLL (SORD), EMD vs MSE / CE in one MLP -> results/ordinal_losses*.csv
src/hierarchical.py        E19: alcohol-only group routing, then feature-based class decisions -> results/hierarchical*.csv
src/hierarchical_sulfur.py E20: separate class 5 first, then route A/B with alcohol + total SO2 -> results/hierarchical_sulfur*.csv
src/hierarchical_thresholds.py E23: shared regression score with global vs router-specific thresholds -> results/hierarchical_thresholds*.csv
src/specialist_56.py       E24: refine six-class predictions with a class-5/6 specialist -> results/specialist_56*.csv
src/mlp_face.py            E27: Keras MLP + FACE exact attributions (separate TF 2.10 env) -> results/mlp_face_*.csv
src/mlp_no_alcohol.py      E28: the E27 MLP without alcohol, FACE importance (TF 2.10 env) -> results/mlp_no_alcohol_*.csv
src/vendor/mlpxai/         FACE explainer, vendored unchanged from github.com/CarlesBou/mlpxai (CC0)
dashboard/          Dash dashboard: app.py (layout, callbacks), eda.py + models.py (numbers), charts.py (figures),
                    findings.py (written interpretation), assets/
figures/            SHAP plots, EBM shape functions, ontram GAM / hybrid / alcohol-effect plots
data/               competition files (gitignored)
oof/                cached base-model predictions (gitignored)
submissions/        generated CSVs (gitignored)
```

## EDA dashboard

```bash
.venv/Scripts/python src/score_drivers.py         # once, ~2 min: the model analysis the "Models" tab reads
.venv/Scripts/python src/hierarchical.py          # E19: alcohol-routed hierarchy for the "Experiments" tab
.venv/Scripts/python src/hierarchical_sulfur.py   # E20: add total sulfur dioxide to A/B routing
.venv/Scripts/python src/alcohol_interactions.py  # E21: focused alcohol x pH / citric-acid comparisons
.venv/Scripts/python src/hierarchical_thresholds.py # E23: replace branch classifiers with score thresholds
.venv/Scripts/python src/specialist_56.py        # E24: specialist refines only first-stage 5/6 predictions
.venv/Scripts/python src/class5_vs_rest.py       # E25: classify quality 5 vs all other qualities
.venv/Scripts/python src/single_tree_regressor.py # E26: single regression tree with nested-CV LightGBM comparison
.venv/Scripts/python src/residual_lgbm.py         # E32: alcohol LightGBM + lambda x residual LightGBM
.venv/Scripts/python src/split_ensemble.py        # E33: alcohol-only / no-alcohol LightGBM blend + SHAP, ~4 min
.venv/Scripts/python src/plot_alcohol_quality.py  # figure: alcohol vs quality (counts, band means, class mix)
.venv/Scripts/python src/alcohol_tree.py          # E34: decision tree on alcohol only
.venv/Scripts/python src/alcohol_linear.py        # E35: linear / polynomial regression on alcohol only
.venv/Scripts/python src/alcohol_isotonic.py      # E36: isotonic regression on alcohol only
.venv/Scripts/python src/feature_trees.py         # E37: one tree per feature, then a final tree on their outputs
.venv/Scripts/python src/alcohol_search.py        # E38: configuration search, alcohol-only tree and isotonic
.venv/Scripts/python src/tsd_linear.py            # E40: shape of total SO2 and pH; linear TSD on top of alcohol
.venv/Scripts/python src/alcohol_losses.py        # E41: CORAL, calibration and QWK-cost losses, alcohol-only models
.venv/Scripts/python src/alcohol_cal.py           # E42: Confidence-Aware Learning (CE + CRL), alcohol-only models
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_face.py  # E27, ~3 min
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_no_alcohol.py  # E28, ~2 min
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_alcohol_constraints.py  # E29
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_residual_lambda.py  # E30
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_residual_face_stability.py  # E31
.venv/Scripts/python dashboard/app.py             # http://127.0.0.1:8050 (--port, --debug)
```

Nine tabs: written findings (the interpretation, with every number computed live), overview (class balance,
correlation with quality, summary statistics), a single-feature explorer (train vs test distribution, mean quality
and class mix across the range), correlations (matrix and a 2-D mean-quality grid), the alcohol step effect, data
quality / train-vs-test drift, a **By class** explorer (feature distributions and a raw-average heatmap by quality
class), models (leaderboard, what the score depends on, and error analysis of out-of-fold predictions), and
experiments E15-E28 (research questions, class imbalance, ordinal loss functions, alcohol-routed hierarchies, alcohol
interactions, UCI vs competition data, router-specific cut points, a class-5/6 specialist, class 5 vs rest, and the
single decision tree with its figure, leaf rules, confusion matrix and public-LB score, FACE on an MLP, and the same MLP without alcohol). Every chart has a table view, and there is a light / dark switch. A tab can be opened from the URL, e.g. `/?tab=models&theme=dark`.

## Ensemble (following Buczak, Horn & Pauly, 2025)

```bash
.venv/Scripts/python src/base_models.py           # ~2 min on 28 cores; cached models are skipped (--force to redo)
.venv/Scripts/python src/ensemble.py --write nnls hill tutz   # existing submissions are not overwritten (--overwrite, --tag)
.venv/Scripts/python src/explain_shap.py --model cat         # or --model lgbm
.venv/Scripts/python src/explain_ebm.py                     # EBM shape functions vs SHAP (--band: with floor(alcohol))
.venv/Scripts/python src/ontram.py                          # 8 ONTRAM models -> oof/ (~9 min on CPU)
.venv/Scripts/python src/ontram.py --report                 # NLL / RPS / QWK of all probabilistic models
.venv/Scripts/python src/ontram.py --interpret              # SI-LS vs CLM, GAM shapes, alcohol curves, hybrid coefficients
```

Base learners: the paper's methods plus boosted variants.

| model | paper name | what it is |
|---|---|---|
| `clm` | CLM | proportional odds (logit) on standardised, log-transformed features |
| `rf_clf` | RF | random forest classifier |
| `naive_of` | naive OF | random forest regression on the scores 1..k |
| `of_qwk` | OSOA | RF regression on optimised scores Phi^-1(midpoints of class intervals), with borders searched by Nelder-Mead on out-of-bag **QWK** (the paper uses Youden's J and suggests kappa as future work) |
| `rfsp` | RFSp | k-1 binary forests for P(Y >= r), combined into class probabilities |
| `lgbm_sp` |  | RFSp construction with LightGBM binary classifiers |
| `lgbm_reg`, `lgbm_clf` |  | LightGBM regression / multiclass (heavily regularised) |
| `ebm` |  | Explainable Boosting Machine regression |
| `cat_reg` |  | CatBoost regression (depth 5, l2 20, 600 trees), explained with SHAP |
| `ontram_si_ls`, `ontram_gam`, `ontram_si_cs`, `ontram_ci`, `mcc` | ONTRAM (Kook et al.) | ordinal neural transformation models, from linear proportional odds to complex intercept; `ontram_gam` gives one log-odds-ratio curve per feature |
| `ontram_hybrid` |  | ONTRAM with a shape network for alcohol only and linear terms for the other 10 features |
| `clm_steps`, `ontram_gam_steps`, `ontram_hybrid_steps` |  | the same models plus 0/1 terms alcohol >= 10, 11, 12, so each coefficient is a jump in log-odds |
| `ebm_band` |  | `ebm` plus `alcohol band` = floor(alcohol) as a 12th feature |

Combiners: `tutz` is the joint ensemble of Tutz (2021) from the paper: a performance-weighted mean of class
probabilities, then expected class and thresholds. The others are `avg` (z-score mean), `nnls` (non-negative
linear stacking), `hill` (Caruana greedy selection) and `stack_lr` (logistic stacking on probabilities).

The combiners are scored by **nested CV**: weights and thresholds are fitted on 4/5 of the OOF rows and scored on
the other 1/5.

**Results, the submission log and the experiment history are in [WRITEUP.md](WRITEUP.md).**
Superseded and side-branch experiments are archived verbatim in [WRITEUP_ARCHIVE.md](WRITEUP_ARCHIVE.md).

## Single-model baseline

`.venv/Scripts/python src/train.py --model {lgbm,ebm,ridge}` runs one model with the old E01 settings (see
[WRITEUP.md](WRITEUP.md)). The tuned models are in `src/base_models.py`.

## References

Main paper (the base learners and the joint ensemble in `src/` follow it):

- Buczak, P., Horn, D., & Pauly, M. (2025). Old but gold or new and shiny? Comparing tree ensembles for ordinal
  prediction with a classic parametric approach. *Journal of Classification, 42*, 364–390.
  https://doi.org/10.1007/s00357-024-09497-9 (open access, CC BY 4.0)

Methods it builds on that are implemented here:

- Hornung, R. (2019). Ordinal forests. *Journal of Classification, 37*(1), 4–17.
  https://doi.org/10.1007/s00357-018-9302-x (`naive_of`, `of_qwk`)
- Tutz, G. (2021). Ordinal trees and random forests: Score-free recursive partitioning and improved ensembles.
  *Journal of Classification, 39*(2), 241–263. https://doi.org/10.1007/s00357-021-09406-4 (`rfsp`, `tutz`)
- Frank, E., & Hall, M. (2001). A simple approach to ordinal classification. In *Machine Learning: ECML 2001*,
  LNCS 2167, 145–156. https://doi.org/10.1007/3-540-44795-4_13 (binary decomposition behind `rfsp`, `lgbm_sp`)
- Kook, L., Herzog, L., Hothorn, T., Dürr, O., & Sick, B. (2022). Deep and interpretable regression models for
  ordinal outcomes. *Pattern Recognition, 122*, 108263. https://doi.org/10.1016/j.patcog.2021.108263
  (`src/ontram.py`; code from the authors: https://github.com/LucasKookUZH/ontram-paper)
- Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). Ensemble selection from libraries of models.
  In *Proceedings of the 21st International Conference on Machine Learning (ICML)*.
  https://doi.org/10.1145/1015330.1015432 (`hill`)

Data:

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine quality. UCI Machine Learning
  Repository. https://doi.org/10.24432/C56S3T (CC BY 4.0). The competition data is a synthetic version generated
  from it; see also https://www.kaggle.com/datasets/yasserh/wine-quality-dataset
