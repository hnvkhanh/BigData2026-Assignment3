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

## Reproducing the report (`Asg3_314561007.pdf`)

Run everything from the repo root, in this order. Every script is seeded, so it gives the same numbers again.
Scripts never overwrite a file that is already in `submissions/`. To regenerate the files, move `submissions/` away
first, or pass `--overwrite` where the script has that flag.

### 1. The final model (submission S5)

```bash
.venv/Scripts/python src/alcohol_tree.py   # -> submissions/alcohol_tree.csv (public LB 0.4459)
```

This fits a depth-3 regression tree on alcohol only (8 leaves, min 100 wines per leaf), then sets 5 cut points by
maximising QWK on out-of-fold scores. It also writes `results/alcohol_tree_{cv,summary,leaves,confusion_counts}.csv`
and the tree figures. The local CV in Table 5 (0.4183) comes from `results/alcohol_tree_summary.csv`.

### 2. The other submissions in Table 5

Five of the rows come from `src/ensemble.py`. It reads the cached out-of-fold predictions in `oof/`, so run
`src/base_models.py` and `src/ontram.py` first. List the models explicitly, because `oof/` now holds more than the
original nine and `nnls` would otherwise pick up all of them.

```bash
.venv/Scripts/python src/base_models.py    # 12 base learners + cat_reg -> oof/ (~2 min)
.venv/Scripts/python src/ontram.py         # ONTRAM models -> oof/ (~9 min on CPU)

# S2 + S3 and Table 2 (the 9 E02 models) -> results/ensemble_cv.csv, ens_nnls.csv, ens_single_lgbm_reg.csv
.venv/Scripts/python src/ensemble.py --models clm rf_clf naive_of of_qwk rfsp lgbm_sp lgbm_reg lgbm_clf ebm \
    --write nnls single:lgbm_reg
# S10 CatBoost (Table 2 row) -> results/ensemble_cv_with_cat.csv, ens_single_cat_reg_with_cat.csv
.venv/Scripts/python src/ensemble.py --models clm rf_clf naive_of of_qwk rfsp lgbm_sp lgbm_reg lgbm_clf ebm cat_reg \
    --tag with_cat --write single:cat_reg
# S6 ONTRAM hybrid -> results/ensemble_cv_alcohol.csv, ens_single_ontram_hybrid_steps_alcohol.csv
.venv/Scripts/python src/ensemble.py --models lgbm_reg clm clm_steps ebm ebm_band ontram_si_ls ontram_gam \
    ontram_gam_steps ontram_hybrid ontram_hybrid_steps --tag alcohol --write single:ontram_hybrid_steps
```

A `single:<model>` combiner depends only on that one model. So `ens_single_cat_reg_with_cat.csv` has the same
predictions as the submitted `ens_single_cat_reg.csv`; only the file name differs.

| Table 5 row | file | command |
|---|---|---|
| Final model (S5) | `alcohol_tree.csv` | `src/alcohol_tree.py` |
| NNLS stacking of 9 models (S2) | `ens_nnls.csv` | `src/ensemble.py` (above) |
| Final model + pH rule (S8) | `alcohol_tree_ph.csv` | `src/zone_features_qwk.py --submit` |
| LightGBM, random search (S11) | `lgbm_searched.csv` | `src/lgbm_search.py --submit` |
| Single tree, 11 features (S4) | `single_tree.csv` | `src/single_tree_regressor.py` |
| LightGBM (S3) | `ens_single_lgbm_reg.csv` | `src/ensemble.py` (above) |
| ONTRAM hybrid (S6) | `ens_single_ontram_hybrid_steps_alcohol.csv` | `src/ensemble.py` (above) |
| CatBoost (S10) | `ens_single_cat_reg.csv` | `src/ensemble.py` (above) |
| EBM (S1) | `ebm.csv` | `src/train.py --model ebm` |
| Isotonic, no class-8 band (S7) | `alcohol_isotonic.csv` | `src/alcohol_isotonic.py` |

The public LB scores are copied from Kaggle; the submission log is in [WRITEUP.md](WRITEUP.md) section 3. The local CV of
each row is printed by its script.

### 3. Numbers and figures in the report

```bash
.venv/Scripts/python src/score_drivers.py            # Table 1 permutation / ablation columns, Table 2 alcohol-only and no-alcohol rows (~2 min)
.venv/Scripts/python src/explain_shap.py --model lgbm # Table 1 SHAP shares -> results/shap_importance_lgbm.csv
.venv/Scripts/python src/research_questions.py       # Q1.3 mean quality per alcohol band -> results/rq_alcohol_bins.csv
# the MLP for six_families.py runs in a separate TensorFlow 2.10 env (~3 min) -> oof/mlp_face.npz
uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
    --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_face.py
.venv/Scripts/python src/six_families.py             # Q1.4 "6,037 wines wrong for all six"
.venv/Scripts/python src/error_overlap.py tree       # Q2.2 tree and LightGBM agree on 97.5 % of wines (stdout)
.venv/Scripts/python src/report_assets.py            # Figure 1, Tables 3, 4 and 6, Figure 2 (needs submissions/alcohol_tree.csv)
.venv/Scripts/python src/report_cv.py                # Q3.1 accuracy 50.3 %, within one class 91.7 %, MAE 0.60, 6 -> 5 errors
.venv/Scripts/python src/explain_ebm.py              # Q4.3 EBM vs LightGBM alcohol effect, correlation 0.99
```

| report item | source |
|---|---|
| Q1.1 class shares, Q1.2 correlations | `data/train.csv`; also shown in the dashboard's Overview tab |
| Table 1 | `results/score_drivers.csv` (permutation, ablation, SHAP share), `results/shap_importance_lgbm.csv` |
| Q1.3 alcohol staircase | `results/rq_alcohol_bins.csv`; the fall above 12.65 % is in `results/alcohol_tree_leaves.csv` |
| Table 2 | `results/ensemble_cv.csv`, `results/ensemble_cv_with_cat.csv` (CatBoost), `results/score_drivers.csv` (alcohol only / without alcohol) |
| Q1.4 cut points vs rounding (+0.08-0.13) | `src/train.py` baselines, E01 in [WRITEUP_ARCHIVE.md](WRITEUP_ARCHIVE.md) |
| Figure 1 | `figures/report/framework.png` |
| Tables 3, 4, 6 | `results/report_ablation.csv` (means, changes, folds better / worse), `results/report_ablation_folds.csv` (per seed and fold), `figures/report/ablation.png` |
| Q3.1 per-class results | `results/report_cv_classes.csv`, `results/report_cv_confusion.csv` (counts averaged over the three seeds) |
| Q3.4 class-8 band (-0.0118 on the LB) | S5 vs S7 in the submission log |
| Figure 2 and the case study | `figures/report/case_study.png`, `results/report_case_study.csv` (wines 16501, 23540, 18304) |
| Q4.3 LightGBM never right on 3 / 4 (5 wines) | error analysis in `src/score_drivers.py`, E13 in [WRITEUP.md](WRITEUP.md) |
| Q4.3 EBM vs LightGBM, correlation 0.99 | `results/ebm_vs_shap.csv` (`corr_ebm_vs_shap_lgbm` for alcohol) |

To redraw the report figures from the saved CSVs without rerunning the ablation, use
`src/report_assets.py --skip-ablation`.

## Data

- `data/train.csv`: 15,000 rows with columns `id`, the 11 features and `quality`. Quality is stored as a
  float (e.g. `7.0`); `load_data()` casts it to int.
- `data/test.csv`: 10,000 rows (ids 15000-24999).
- The submission header is **`id,quality`** (lowercase `id`).
- Train has classes 3-8: 3: 87, 4: 459, 5: 6307, 6: 6059, 7: 1884, 8: 204. There are no missing values.
- The data is synthetic, generated from the red-wine part of UCI Wine Quality. Alcohol is by far the strongest
  single signal (Spearman 0.39); volatile acidity's correlation with quality is about 0.

## Layout

```
src/common.py            load_data, qwk, cut-point fitting (regression score -> classes), folds, write_submission
src/alcohol_tree.py      the final model: depth-3 regression tree on alcohol + QWK cut points -> submissions/alcohol_tree.csv
src/base_models.py       base learners -> oof/<name>.npz (OOF + test predictions)
src/ontram.py            ONTRAM ordinal neural networks (Kook et al. 2022) -> oof/
src/ensemble.py          combiners over oof/, scored by nested CV -> results/ensemble_cv[_tag].csv, submissions/ens_*.csv
src/train.py             single-model baselines (EBM submission S1)
src/alcohol_isotonic.py, src/alcohol_search.py, src/single_tree_regressor.py, src/lgbm_search.py, src/zone_features_qwk.py
                         the comparison submissions in Table 5
src/score_drivers.py     which features the QWK score depends on (permutation, drop-column, alcohol-only)
src/explain_shap.py      TreeSHAP for LightGBM / CatBoost
src/explain_ebm.py       EBM shape functions vs LightGBM SHAP
src/research_questions.py, src/six_families.py, src/error_overlap.py, src/mlp_face.py
                         supporting numbers for Q1-Q2 (alcohol bands, shared errors, tree vs LightGBM agreement)
src/report_assets.py     ablation (Tables 3, 4, 6), framework and case-study figures
src/report_cv.py         per-class CV results of the final model (Q3.1)
src/vendor/mlpxai/       FACE explainer used by mlp_face.py, vendored unchanged from github.com/CarlesBou/mlpxai (CC0)
dashboard/               Dash EDA dashboard
figures/report/          the report's figures; other figures/ folders come from the side experiments
results/                 CSV outputs of every script
data/, oof/, submissions/  competition files, cached OOF predictions, generated CSVs (gitignored)
```

The other scripts in `src/` are side experiments that did not change the final model. They are documented in
[WRITEUP.md](WRITEUP.md) and [WRITEUP_ARCHIVE.md](WRITEUP_ARCHIVE.md).

## Dashboard

```bash
.venv/Scripts/python src/score_drivers.py         # once, ~2 min: the model analysis the "Models" tab reads
.venv/Scripts/python dashboard/app.py             # http://127.0.0.1:8050 (--port, --debug)
```

Tabs: written findings, overview (class balance, correlation with quality, summary statistics), a single-feature
explorer, correlations, the alcohol step effect, data quality / train-vs-test drift, a by-class explorer, models
(leaderboard, what the score depends on, error analysis), and experiments (results of the side experiments in
WRITEUP.md). Every chart has a table view, and there is a light / dark switch. A tab can be opened from the URL, e.g. `/?tab=models&theme=dark`.

## Base models and combiners (following Buczak, Horn & Pauly, 2025)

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
