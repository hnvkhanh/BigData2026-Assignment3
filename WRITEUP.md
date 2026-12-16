# HW3 Experiment Log: Wine Quality (QWK)

Competition: `nycu-big-data-2026-fall-assignment-3`. It closes **2026-12-22 15:55 UTC** and is graded on QWK
and on explainability. The README covers how to run the code. This file records what was tried and what came
of it. Add new experiments at the bottom of section 4 and new rows to the submission log.

## 1. Status at a glance

| | |
|---|---|
| Best nested-CV QWK | 0.4215: LightGBM regression (`single:lgbm_reg`), tied with `single:lgbm_sp`. CatBoost scores 0.4200 (E08). |
| Best interpretable-by-design model | 0.4183: an 8-leaf depth-3 tree on alcohol only (E34), five rules. It ties `lgbm_reg` on the same folds (0.4178 in that protocol). The CLM + alcohol steps (`clm_steps`, E11-E12, 14 coefficients) scores 0.4168. In the 15-fold E38 protocol: isotonic on alcohol (cap 12.65) 0.4189, the tree 0.4172, `lgbm_reg` 0.4193 (E44). **With the fixed cut-point fitter (E52, `fit_thresholds_cd`): tree 0.4207, isotonic 0.4211, `lgbm_reg` 0.4206, a three-way tie; the CV tree now gives the 12-12.65 % band class 8 as S5 does (14 of 15 folds), and the same fitter on all of train reproduces S5 exactly.** |
| Tried since E38, no change to the picks | E39 class rebalancing on the alcohol-only models (weights, SMOTE: -0.002 to -0.05). E40 total SO2 / pH on top of alcohol (a line in SO2 adds nothing once alcohol is known). E41 CORAL, calibration and QWK-cost losses (within +/-0.001, or worse for median-like losses). E42 Confidence-Aware Learning (within +/-0.001). E43 LinearSVR on alcohol (= the OLS line, 0.4165). E44 HistGradientBoosting (alcohol 0.4165; all features 0.4197, = `lgbm_reg`) and LinearSVR on all features (0.4067-0.4126, above Ridge 0.4050 but below the trees). E45 IsolationForest gate with fallbacks (AUC 0.53 for errors; every fixed fallback loses). E46 VotingRegressor / VotingClassifier (best vote, isotonic + `lgbm_reg`, 0.4209 vs 0.4193, +0.0016 +/- 0.004 and picked from 15 votes, so noise; argmax and hard voting lose 0.05). E47 StackingRegressor of isotonic + `lgbm_reg` (learns about 49 / 51 weights; 0.4190-0.4200, below the 50/50 vote's 0.4209 and level with `lgbm_reg`). E48 IsolationForest per class on the chemistry without alcohol (AUC 0.506 for errors, chance; every fallback loses). E49 the reverse, a chemistry-only model gated by alcohol IsolationForests (the gate finds errors, AUC 0.56, but the hybrid is below the alcohol tree on 15/15 folds at every rate). E50 a chemistry-only LightGBM inside each confused alcohol zone of the tree (AUC 0.53-0.55 for the confused pair; the one gain, +0.003 at 12-12.65 %, is mostly kept by shuffled scores). E51 feature by feature and in pairs inside those zones (best CV AUC 0.52-0.55, at the shuffled-label chance level; the one consistent effect, lower pH for 7s than 6s, is about 0.2 SD). In QWK, single features in z56 / z10 / z67 are within +/-0.0014 of the tree; pH in the 12-12.65 % zone gains +0.0052 (13/15 folds; +0.0046, 20/2 on 25 fresh folds), about 0.003-0.004 beyond its shuffle control: but that was against fold trees that mostly give that band class 7; against S5's all-8 band the pH split gains -0.0004 (13/12 folds). Submitted as S8 (`alcohol_tree_ph.csv`): public LB 0.4441, -0.0018 vs S5. Every zone's best feature at once: +0.0019 vs the CV tree. No change to the picks. E52 fixed the CV protocol's cut-point fitter (see the interpretable-model row). E53 broke S5's QWK loss down: 22 % is 6 -> 5 under 10 % alcohol, the 11-12 % zone costs most per wine, classes 3/4/8 are 5 % of wines and 25 % of the cost; no feature separates them (only pH, pooled, at about 0.3 SD). E60 compared the models' mistakes: models with alcohol share 97-99 % of their errors, full LightGBM vs the alcohol tree differ on 2.5 % of wines, a per-zone hybrid gains nothing. E61 Weighted Kappa Loss on the MLP: raw argmax QWK 0.414, but 0.411-0.416 once cut points are fitted, below `lgbm_reg`. E62 LightGBM LambdaRank and XGBoost pairwise rankers: 0.4189-0.4205 vs `lgbm_reg` 0.4203, 97-98 % the same classes. E63 re-ran the alcohol tree's CV search with the fixed fitter on 81 settings: S5's depth-3 / min-leaf-100 setting is still the best, nested selection is -0.0015. E64 nested random search of LightGBM (81 settings): E06 is near the flat top, best +0.0011, nested +0.0003 +/- 0.0028. E67 majority vote over the base models (PS S3E5 3rd place): best +0.0010, within noise. E68 CatBoost + LightGBM + XGBoost + MLP + tree + ridge on 11 features: 6,037 wines wrong for all six (209 if independent), best blend 0.4217 vs 0.4215. E69 the MLP differs from the trees only in the 12-12.65 % band (fewer 8s), which QWK penalises; blending it loses. E70 a gate tree choosing between the alcohol tree and a total-SO2 tree: which wines the SO2 tree alone gets right is chance level; the unweighted gate keeps the alcohol tree on 98 % of wines (-0.005), the squared-error-weighted one loses 0.07. E71 polynomial regression on all 11 features: degree 1 0.4045 (= Ridge), degree 2 0.398, degree 3 overfits; same mistakes as the trees and no class 8, so blended with `lgbm_reg` it loses 0.0017. |
| Best public LB | 0.4459: `alcohol_tree.csv` (S5, alcohol-only tree), level with `ens_nnls.csv` (0.4446) within noise |
| Planned final picks | `alcohol_tree.csv` (S5: glass box, five rules, best public LB) + `ens_single_lgbm_reg.csv` (S3: best nested CV, exact TreeSHAP). `ens_nnls.csv` (S2) is the alternative hedge. S7 confirmed S5's 12-12.65 % -> 8 rule: removing it cost 0.0118 on the public LB. |
| Noise level | about +/-0.009 QWK between CV folds, and probably +/-0.01-0.015 on the public LB. Gaps under 0.005 are noise. |

## 2. Evaluation protocol

- **Base CV:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on `quality` (`common.folds`). Every
  base model uses the same folds, so their out-of-fold (OOF) predictions are comparable and can be stacked.
- **Rounding:** the models output a continuous score (a regression value or the expected class). Cut points
  for classes 3-8 are fitted to maximise QWK (`common.fit_thresholds`: initialised at the quantiles that match
  the class frequencies, then Nelder-Mead with restarts).
- **Nested CV (the honest number):** `ensemble.py` fits weights and cut points on 4/5 of the OOF rows and scores
  the other 1/5 (outer `StratifiedKFold(5, random_state=2026)`). It reports the mean +/- sd over the 5 outer
  folds. Single models go through the same procedure, so their scores are comparable with the ensembles'.
- **"OOF (optimistic)"** means the cut points were fitted and scored on the same OOF rows. That inflates the
  score by roughly 0.003 and is only good for comparing settings against each other.

## 3. Submission log

| # | date | file | method | CV QWK | public LB | notes |
|---|---|---|---|---|---|---|
| S1 | 2026-11-30 | `ebm.csv` | EBM regression (`train.py`, E01) | 0.415 (OOF, optimistic) | 0.4363 | old threshold fitter |
| S2 | 2026-11-30 | `ens_nnls.csv` | NNLS stacking over 9 base models (E06) | 0.4207 +/- 0.009 | 0.4446 | alternative hedge; weights: lgbm_clf .139, lgbm_reg .135, rf_clf .038, ebm .034 (on z-scored scores) |
| S3 | 2026-11-30 | `ens_single_lgbm_reg.csv` | LightGBM regression, regularised (E06) | **0.4215** +/- 0.009 | 0.4409 | final pick (best nested CV, exact TreeSHAP) |
| S4 | 2026-12-14 | `single_tree.csv` | single depth-3 regression tree, 8 leaves (E26) | 0.4057 +/- 0.023 | 0.4414 | glass-box reference; LB tie with S3 is within noise |
| S5 | 2026-12-14 | `alcohol_tree.csv` | depth-3 regression tree on alcohol only, 8 leaves (E34) | 0.4183 +/- 0.009 (E34 protocol) | **0.4459** | final pick (glass box); 379 test wines predicted 8 from one leaf |
| S6 | 2026-12-14 | `ens_single_ontram_hybrid_steps_alcohol.csv` | ONTRAM hybrid + alcohol steps: shape network for alcohol, linear terms for the rest (E12) | 0.4165 +/- 0.009 | 0.4375 | logged late (submitted with E12, before S5); within LB noise of S3 |
| S7 | 2026-12-15 | `alcohol_isotonic.csv` | isotonic regression on alcohol, no cap (E36) | 0.4168 (E36 protocol) | 0.4341 | probe of S5's class-8 band: identical to S5 except the 379 test wines at 12.0-12.6 % alcohol, which get 7 instead of 8. -0.0118 against S5, so the band helps on the public LB too |
| S8 | 2026-12-15 | `alcohol_tree_ph.csv` | S5 + pH rule: at 12-12.65 % alcohol, a pH-only LightGBM splits the band (E51) | +0.0046 vs the CV tree, but -0.0004 vs S5's all-8 band (E51 `--vs-s5`) | 0.4441 | identical to S5 except 128 of the 379 band wines (pH 3.33-3.61) moved 8 -> 7. -0.0018 against S5, as the corrected CV predicts: no gain over S5. Not a final pick |
| S9 | 2026-12-16 | `alcohol_tree_bagged.csv` | 100 bootstrap depth-3 alcohol trees, averaged (E59) | 0.4215 (E59 protocol) | 0.4459 | identical predictions to S5 on every test wine, so the identical LB score is expected; confirms the file matches S5. Not a new pick |
| S10 | 2026-12-16 | `ens_single_cat_reg.csv` | CatBoost regression (E08) | 0.4200 +/- 0.009 | 0.4367 | -0.0092 against S5 and -0.0042 against S3 (`lgbm_reg`); within LB noise of the other boosted models, but the lowest public score of the submitted regression models. Not a pick |
| S11 | 2026-12-16 | `lgbm_searched.csv` | best LightGBM setting of the E64 nested random search (lr 0.005, 400 trees, 15 leaves, min leaf 100, subsample 0.9, colsample 1.0, lambda 1; 3 seeds; `python src/lgbm_search.py --submit`) | 0.4224 (E64 per-setting mean; 0.4216 nested) | 0.4440 | +0.0031 against S3 (`lgbm_reg`, 0.4409) and -0.0019 against S5 (0.4459). Both gaps are within the +/-0.01 LB noise, and E64's nested gain over E06 is only +0.0003, so the LB gap to S3 is most likely noise. 98 % of its test classes equal S3's. Not a new pick |

Generated but not submitted: `lambdarank_lgbm.csv` (E62, best LightGBM LambdaRank: groups of 200, default gain; nested CV 0.4205 vs `lgbm_reg` 0.4203; `python src/rankers.py --submit`), `ens_single_lgbm_sp.csv` (0.4215), `ens_hill.csv` (0.4208), `ens_tutz.csv`
(0.4173), and the E01 baselines `lgbm.csv` and `ridge.csv`. E08 added `ens_single_cat_reg.csv` (0.4200),
`ens_avg_with_cat.csv` (0.4210) and `ens_nnls_with_cat.csv` (0.4186). The last one predicts only 29 wines as
class 8, so its cut points look unstable; do not submit it. E32 added `residual_lgbm.csv`, which in effect is the
alcohol-only model (lambda 0.1 on all OOF rows; it changes no class). E33 added `ens_split_nnls.csv` (0.4164; it
predicts no class 8). E34 added `alcohol_tree.csv`, submitted as S5. E35-E36 added `alcohol_linear.csv`
(degree 3, 0.4171) and `alcohol_isotonic.csv` (0.4168). E37 added `feature_trees.csv` (0.4174).

> The E08 run briefly overwrote the submitted `ens_nnls.csv`. It was regenerated from the same 9 models
> (deterministic; the class counts and weights match S2 exactly). `ensemble.py` now refuses to overwrite an
> existing submission unless `--overwrite` is given. Use `--tag` for runs on a different model set.

## 4. Experiments

Kept in full: the experiments behind the final picks (E06, E34, E38, E52), the explainability story (E08, E10,
E13, E15) and the latest analysis (E51, E53-E64). The rest are indexed at the end of this
section and archived.

### E06: regularised LightGBM + ensembles (current best) (2026-11-30)
- **Setup:** `LGBM_BASE` changed to `num_leaves=7, min_child_samples=100, lr=0.01, subsample=0.7,
  colsample=0.7, lambda=5`, with 800 trees for regression and binary models and 600 for multiclass.
  `lgbm_reg`, `lgbm_clf` and `lgbm_sp` were refit, and all combiners rerun (`results/ensemble_cv.csv`).
- **Results** (nested CV):

  | method | QWK |
  |---|---|
  | single:lgbm_reg | **0.4215** +/- 0.009 |
  | single:lgbm_sp | 0.4215 +/- 0.008 |
  | hill | 0.4208 +/- 0.010 |
  | nnls | 0.4207 +/- 0.009 |
  | single:naive_of | 0.4202 +/- 0.007 |
  | single:rf_clf | 0.4189 +/- 0.009 |
  | avg | 0.4188 +/- 0.010 |
  | stack_lr | 0.4187 +/- 0.010 |
  | single:rfsp | 0.4181 +/- 0.005 |
  | single:of_qwk | 0.4180 +/- 0.007 |
  | tutz | 0.4173 +/- 0.010 |
  | single:lgbm_clf | 0.4172 +/- 0.007 |
  | single:ebm | 0.4139 +/- 0.013 |
  | single:clm | 0.4040 +/- 0.010 |
  | tutz_argmax | 0.3652 +/- 0.011 |
- **Weights (fitted on all OOF rows):** hill used lgbm_clf .40, lgbm_reg .24, rf_clf .20, lgbm_sp .12 and
  ebm .04. NNLS is given in S2. Tutz weighted all its members almost equally (about 0.19-0.20 each,
  including the CLM).
- **Takeaway:** no combiner beats the best single model. The models agree on whatever is learnable, so
  there is little diversity for an ensemble to exploit.

### E08: CatBoost + SHAP (2026-11-30)
- **Goal:** test CatBoost as another boosted model, and produce SHAP explanations for the report.
- **Setup:** scratch sweep of `CatBoostRegressor` (OOF, optimistic), then the best setting added to
  `base_models.py` as `cat_reg`. The ensembles were rerun over 10 models (`ensemble.py --tag with_cat`, which
  writes `results/ensemble_cv_with_cat.csv`). `src/explain_shap.py` fits the model on all of train and
  explains the test set with `shap.TreeExplainer`.
- **Sweep** (OOF, optimistic; regularised LightGBM scored 0.4228 on the same metric):

  | depth | l2_leaf_reg | lr | iterations | QWK |
  |---|---|---|---|---|
  | 6 | 3 | 0.03 | 1000 | 0.4079 (close to CatBoost defaults) |
  | 4 | 10 | 0.03 | 1000 | 0.4158 |
  | 4 | 10 | 0.02 | 1500 | 0.4194 |
  | 3 | 10 | 0.03 | 1500 | 0.4184 |
  | 5 | 20 | 0.03 | 1000 | 0.4201 |
  | 6 | 30 | 0.02 | 1200 (+ min_data_in_leaf 100, Bernoulli 0.7) | 0.4168 |
  | **5** | **20** | **0.03** | **600** | **0.4229** |
  | 5 | 20 | 0.015 | 1500 | 0.4217 |
  | 5 | 50 | 0.03 | 1000 | 0.4218 |
  | 4 | 20 | 0.01 | 2500 | 0.4205 |
- **Results** (nested CV): `single:cat_reg` scored **0.4200 +/- 0.011**, below lgbm_reg (0.4215) and about
  equal to naive_of (0.4202). Adding it to the blends: avg 0.4210 (up from 0.4188), hill 0.4195 (down from
  0.4208), nnls 0.4186 (down from 0.4207), stack_lr 0.4160. NNLS gave it weight 0.063. None of these changes
  is outside the noise.
- **SHAP** (CatBoost; LightGBM gives nearly the same numbers): the explanations are exact. base + sum(SHAP)
  matches the prediction to 1e-15, and CatBoost's native `ShapValues` equal `shap.TreeExplainer` to 0.
  Mean |SHAP| in quality points:

  | feature | CatBoost | LightGBM |
  |---|---|---|
  | alcohol | 0.288 (68%) | 0.285 (67%) |
  | total sulfur dioxide | 0.028 | 0.028 |
  | sulphates | 0.022 | 0.022 |
  | free sulfur dioxide | 0.018 | 0.021 |
  | fixed acidity | 0.014 | 0.013 |
  | citric acid / chlorides / volatile acidity / pH / density | 0.008-0.011 each | 0.009-0.013 each |
  | residual sugar | 0.002 | 0.002 |

  Figures are in `figures/shap_cat/` and `figures/shap_lgbm/` (importance, beeswarm, dependence and local
  plots). The tables are in `results/shap_importance_{cat,lgbm}.csv`.
- **Alcohol has a step effect.** Its SHAP contribution is flat within each whole-number band and jumps at
  10, 11 and 12 % (from about -0.26 to +0.05 to +0.45 to +0.75). The raw data shows the same pattern: mean
  quality is 5.37 for alcohol in [9.8, 10) and 5.76 in [10, 10.2), then 5.77 in [10.8, 11) and 6.14 in
  [11, 11.2). This is probably an artifact of the synthetic generator. It also helps explain why the linear
  CLM is the weakest model.
- **Other effects:** total SO2 above about 40 lowers quality slightly. Sulphates around 0.7-0.9 raise it
  slightly. Volatile acidity is close to irrelevant.
- **Takeaway:** CatBoost matches LightGBM but does not beat it, and adds nothing to the ensembles. Its main
  value is a second, independent tree model that gives the same SHAP story, which makes the explanation
  more credible. Keep `lgbm_reg` as the primary submission.

### E10: EBM shape functions vs SHAP (2026-12-14)
- **Goal:** compare an explanation that is the model itself (EBM shape functions) with a post-hoc one (TreeSHAP of
  LightGBM), and see whether they tell the same story.
- **Setup:** `src/explain_ebm.py` fits the `ebm` settings (`interactions=10`, 14 outer bags) on all of train and
  explains the test set. An EBM is additive (prediction = intercept + one term per feature + 10 pair terms), and
  each term is centred on the training data, so a main-effect term f_j(x_j) is in the same units as a SHAP value
  (quality points, 0 = average wine). intercept + sum of terms reproduces `predict` to 4e-15. Comparison numbers
  are per test wine: EBM's term value vs LightGBM's SHAP value for the same feature
  (`results/ebm_vs_shap.csv`, `results/ebm_terms.csv`).
- **Results:**

  | feature | EBM mean \|term\| | LightGBM mean \|SHAP\| | correlation, per wine |
  |---|---|---|---|
  | alcohol | 0.284 | 0.285 | **0.992** |
  | total sulfur dioxide | 0.039 | 0.028 | 0.960 |
  | free sulfur dioxide | 0.031 | 0.021 | 0.958 |
  | sulphates | 0.025 | 0.022 | 0.949 |
  | fixed acidity, citric acid, chlorides, volatile acidity, density | 0.011-0.016 | 0.009-0.013 | 0.85-0.92 |
  | pH | 0.009 | 0.009 | 0.50 |
  | residual sugar | 0.005 | 0.002 | 0.25 |

  The 10 pair terms add 0.033 in total (7% of all term importance). The largest pair is pH x alcohol at 0.006, so
  the model is almost purely additive.
- **Agreement:** the two methods rank the features the same way (alcohol >> total SO2 > free SO2 / sulphates >
  the rest), and the shapes overlap closely for every feature with a real effect (`figures/ebm/vs_shap.png`).
  The low correlations for pH and residual sugar come from effects that are about zero in both models, so they
  are noise.
- **Alcohol:** EBM gives each of the 60 distinct alcohol values its own bin, so its shape function shows the steps
  at 10, 11 and 12 % directly (`figures/ebm/shapes.png`), just as the trees do. On top of that it adds small ramps
  within each band, and a drop above 12.7 % where there are few wines.
- **Where they differ:** in the sparse tails. EBM keeps going down for total SO2 above 100 (to -0.14) while
  LightGBM flattens at about -0.08. LightGBM's `min_child_samples=100` cannot isolate the few wines out there, and
  EBM's per-feature boosting can. The same happens for free SO2 above 35 and density above 1.000. This is why the
  EBM importances for the SO2 features are larger.
- **Takeaway:** a glass-box model and a post-hoc explanation of a different black box give the same picture,
  feature by feature, which is strong evidence that the explanation reflects the data rather than one model's
  quirks. EBM is still 0.0076 below LightGBM in nested CV (E11 paired table).

### E13: what the score depends on (2026-12-14)
- **Goal:** explain why every model lands at about 0.42, and find which features the QWK score itself (not the
  predictions) depends on.
- **Setup:** `src/score_drivers.py` refits LightGBM regression (the `lgbm_reg` settings) on feature subsets with
  the base folds and scores each with the nested CV of `ensemble.py`. Writes `results/score_drivers.csv`,
  `score_forward.csv`, `score_variants.csv` and `score_ceiling.json`. The results are shown in the dashboard's
  "Models: why the score" tab.
- **Results** (nested CV):

  | variant | QWK |
  |---|---|
  | alcohol only (raw value) | 0.4165 |
  | alcohol band only, floor(alcohol) | 0.4187 |
  | alcohol band + the other 10 features | 0.4217 |
  | all 11 features (`lgbm_reg`, seed 42) | 0.4215 |
  | the same model, 5 other seeds | 0.4194 +/- 0.0018 |
  | the 10 features without alcohol | 0.1506 |

  - Shuffling alcohol at prediction time costs 0.425 QWK, which takes the model to about 0. No other feature costs
    more than 0.0041 when shuffled (total SO2 0.0041, pH 0.0027) or 0.0045 when left out of training (pH 0.0045,
    sulphates 0.0037, free SO2 0.0034).
  - Greedy forward selection: alcohol gives 0.4165, and each later step moves the score by at most 0.0033.
  - If labels were drawn from `lgbm_clf`'s own predicted probabilities, its predictions would score
    0.406 +/- 0.008; the real score is 0.417.
  - Error analysis of `lgbm_reg` (nested predictions): scores span 5.28-6.54 (1st-99th percentile). True class 3
    averages a higher score (5.70) than class 5 (5.50), and class 8 a lower one than class 7 (5.89 vs 6.04). Only
    5 wines are predicted as 3 or 4, none correctly; class 8 recall is 5%. Classes 3, 4 and 8 are 5% of the wines
    but 25% of the QWK penalty.
- **Takeaway:** the score is almost entirely the whole-number alcohol band. Everything else adds about 0.003,
  similar to the seed-to-seed spread, and the remaining errors are about what the model's own probabilities
  predict for pure noise. The seed-42 score of 0.4215 is 1.2 seed SDs above that model's average, so the gap to
  the CLM + steps (0.4168) is about 0.0025 rather than 0.0047.

### E15: three research questions: importance, the alcohol curve, acidity x residual sugar (2026-12-14)
- **Setup:** `src/research_questions.py` (about 1 minute). Results: `results/rq_*.csv`, `figures/research/q1-q3*.png`.
  Model-based tests use `lgbm_reg` (LGBM_BASE, 800 trees) and the nested CV of E13/E14.

**Q1. Which chemical measurements contribute most to predicted quality?**
- Seven measures, side by side (`rq_importance.csv`): Spearman with quality, mutual information, TreeSHAP share,
  EBM term share, permutation and drop-column QWK loss (E13), and the CLM coefficient per SD (E12).
- **Alcohol, by a wide margin, on every measure.** It holds 67% of the TreeSHAP importance and 57% of the EBM's.
  Shuffling it costs 0.425 QWK; shuffling any other feature costs at most 0.004.
- **The runners-up: total SO2, then sulphates and free SO2.** By mean rank across the seven measures, total SO2
  is 2nd (CLM: lower quality with more SO2, CI excludes 0), sulphates 3rd and free SO2 4th. Fixed acidity is 5th.
  Residual sugar and volatile acidity come last.
- **Past alcohol, the order is not robust.** On the 10 other features, the median Kendall tau between two
  measures is 0.29.
  - The three model-based shares agree with each other: SHAP vs EBM 0.87, EBM vs CLM 0.82.
  - The score-based measures do not agree with them. Drop-column loss correlates at -0.24 to 0.29 with the rest.
    This fits E13: each of these features moves QWK by less than the seed noise (0.002).
  - Defensible claim: "alcohol, then the SO2 pair and sulphates". Not a full ranking.

**Q2. Does alcohol raise predicted quality only up to a certain concentration?**
- **Yes. The rise stops at about 12.5% and partly reverses above 13%.**
  - Mean quality per 0.5% bin: 5.38 (9-10%), 5.75 (10-11%), 6.17 (11-12%), 6.51 / 6.44 (12-12.5 / 12.5-13%).
    Above 13% it drops to 6.04, 5.78 and 6.00 (n = 28, 9, 6).
  - Wines at 13% or more score 0.50 lower than wines at 12.0-12.9%: n = 43, Welch p = 0.002, Mann-Whitney
    p = 0.0003. Against 12.5-12.9% alone, the gap is -0.46 (p = 0.005).
- **Hinge regressions place the turning point at about 12%.**
  - Below the knot, the slope is +0.38 per % in every fit.
  - With the knot at 12%, the slope after it is -0.00 (p = 0.98): a plateau.
  - With the knot at 12.5% or 13%, the slope after it turns negative (-0.61 and -1.18 per %).
- **The model learned the same shape.** The `lgbm_reg` partial dependence steps 5.39 → 5.72 → 6.13 → 6.45 at
  10, 11 and 12%. It is flat at 6.46 to 12.6%, then drops to 6.32 and stays there to 14%. The mean TreeSHAP for
  alcohol is +0.79 at 12-12.5% and +0.64 to +0.66 above 13%.
  - The model drops less than the raw data (-0.14 vs -0.50) because min_child_samples = 100 smooths the
    43-wine tail.
- **Caveat:** only 0.3% of the training wines lie above 13%. The decline is significant, but its size is
  uncertain (95% CI of the >= 13% mean: 5.70-6.25). Since the data are synthetic, it may be an artifact of the
  generator rather than wine chemistry.

**Q3. Does acidity combined with residual sugar matter more than either feature on its own?**
- **No, on all three tests. Acid measures tested:** fixed acidity, volatile acidity, citric acid, pH.
- **(a) SHAP interaction values** (`lgbm_reg`, 4,000 rows, all 55 pairs):
  - The four acid x sugar pairs rank #47, #49, #51 and #55 (the weakest pair of all). Together they hold 0.38%
    of the explanation.
  - The strongest interactions all involve alcohol: pH x alcohol #1, citric acid x alcohol #2, then
    free x total SO2. Pairs with alcohol make up 10.2% of the 23.4% interaction total. EBM's top pair is also
    pH x alcohol (E10).
- **(b) Variance explained after removing the alcohol-band means** (5 x 5 quintile grids, `rq_acid_sugar_anova.csv`):
  - Sugar alone: 0.014%. The acid measure alone: 0.03-0.05%. Both additively: 0.04-0.06%.
  - The full grid (interaction) adds 0.02-0.08 points on 16 extra parameters, which is what noise produces.
  - Interaction F tests: p = 0.71-1.00, none significant even before the Bonferroni correction.
  - Neither feature matters on its own, and the combination does not either.
- **(c) Interaction-constrained LightGBM** (nested QWK, 6 seeds, paired against the fully additive model at 0.4170):

  | variant | QWK | vs additive |
  |---|---|---|
  | additive (no interactions) | 0.4170 | |
  | + acid x sugar pairs only | 0.4164 | -0.0006 +/- 0.0007 |
  | + every feature x alcohol pair | 0.4191 | +0.0021 +/- 0.0023 |
  | all interactions (`lgbm_reg`) | 0.4197 | +0.0027 +/- 0.0018 |
  | `lgbm_reg` + sugar / fixed-acidity ratio | 0.4209 | +0.0039 +/- 0.0013 |
  | `lgbm_reg` + the same ratio, shuffled (control) | 0.4207 | +0.0037 +/- 0.0011 |

  - Allowing acid x sugar interactions slightly hurts.
  - The sugar/acid ratio's +0.0011 over `lgbm_reg` is matched by the shuffled control (+0.0010). Any extra
    column changes LightGBM's column sampling, so the ratio carries no information.
  - The small gain from interactions comes from pairs with alcohol, not from acid x sugar.
- **Why the question had a plausible "yes":** in real wine, perceived sweetness depends on the sugar-to-acid
  balance. These data do not support it: residual sugar is the weakest feature on most measures, and it carries
  no signal either alone or combined with any acid measure.

### E34: a decision tree on alcohol alone (2026-12-14)
- **Goal:** how much of the E26 single tree (all 11 features) and of LightGBM remains when the model sees only
  alcohol. A tree on one feature is a step function: each leaf is an alcohol interval.
- **The data first** (`src/plot_alcohol_quality.py`, `figures/alcohol_quality.png`,
  `results/alcohol_quality_bins.csv`). Three panels over 0.1% alcohol bins of the training data. The figure suits
  the report's opening:
  1. **Wines per bin.** 8,108 of 15,000 wines have under 10% alcohol (peak: 2,094 at 9.5%). Bins above 12% hold
     about 40-150 wines.
  2. **Mean quality with 95% CIs.** The band means are 5.38 (9-10%), 5.75 (10-11%), 6.17 (11-12%) and 6.48
     (12-13%). The CIs of neighbouring bands do not overlap, while inside a band almost every bin's CI crosses the
     band mean. Quality drops to 6.17 at 12.9% and 5.98 at 13%+.
  3. **Class mix per bin** (diverging colours: reds 3-5, blues 6-8; both arms pass the dataviz palette validator).
     Below 10% the mix is about 60% class 5 and 35% class 6; in 10-11% about 30/50 with 13% class 7; in 11-12% about
     15/45/33; at 12-12.6% class 7 is 50-69% and class 8 up to 8%. The mix is the same in every bin of a band.
     Classes 3 and 4 are 3-5% of almost every bin, and the 35% of class-6 wines under 10% have the same alcohol as
     the class-5 wines, which is the 5/6 confusion every model shares.
- **Setup:** `src/alcohol_tree.py`. The protocol is E26's: nested 5-fold CV (outer seed 2026). Depth (1-6) and
  minimum leaf size (50-400) are chosen by 4-fold inner OOF QWK, and the cut points are fitted on those inner OOF
  scores. The comparisons, on the same outer and inner splits, are the E26 tree on all 11 features, LightGBM on
  alcohol only and LightGBM on all 11 (`lgbm_reg`). The final tree is tuned by 5-fold OOF on all of train.
- **Results** (`results/alcohol_tree_{cv,summary,confusion_counts}.csv`):

  | model | QWK | vs alcohol tree | folds better than the alcohol tree |
  |---|---:|---:|---:|
  | **tree, alcohol only** | **0.4183 +/- 0.009** | | |
  | LightGBM, all 11 features | 0.4178 +/- 0.008 | -0.0005 | 1/5 |
  | LightGBM, alcohol only | 0.4155 +/- 0.007 | -0.0028 | 1/5 |
  | tree, all 11 features (E26) | 0.4057 +/- 0.023 | -0.0126 | 0/5 |

  - The other ten features *hurt* a single tree. Their splits use up leaves and samples that alcohol needed, and the
    all-feature tree collapses on fold 2 (0.361), while the alcohol tree stays at 0.403-0.429.
  - This protocol tunes the cut points on inner folds, so its LightGBM score (0.4178) is below the 0.4215 of the
    ensemble protocol. Compare within the table only.
- **The final tree** (depth 3, min leaf 100, 8 leaves; `results/alcohol_tree_leaves.csv`,
  `figures/alcohol_tree.png`, `figures/alcohol_tree_diagram.png`):

  | alcohol | wines | mean quality | class |
  |---|---:|---:|---:|
  | < 9.97 (2 leaves) | 8,108 | 5.34-5.38 | 5 |
  | 9.97-10.95 (2 leaves) | 3,647 | 5.74-5.76 | 6 |
  | 10.95-11.95 (2 leaves) | 2,499 | 6.14-6.18 | 7 |
  | 11.95-12.65 | 557 | 6.51 | 8 |
  | > 12.65 | 189 | 6.26 | 7 |

  The main splits fall at the whole numbers. The extra splits (9.85, 10.75, 11.15) separate leaves whose means differ
  by less than 0.05 and the same class. The 12.65 split is the dip above about 12.7% (E15).
- **Public LB (S5, 2026-12-14):** `alcohol_tree.csv` scored **0.4459**, the best public score so far: +0.0013
  over `ens_nnls` (0.4446) and +0.005 over `lgbm_reg` (0.4409). Both gaps are inside the +/-0.01-0.015 public-LB
  noise. It shows the five-rule tree is not worse than LightGBM or the ensemble on unseen wines; it does not show
  it is better.
- **Weak spots:** no class 3 or 4 is ever predicted. Of the 6,059 class-6 wines, 1,858 are predicted 6 and 2,804
  are predicted 5. The class-8 leaf (mean 6.51) sits just above the 7|8 cut point (6.45): it predicts 8 for 379 test
  wines but gets only 16 of 204 class-8 wines right in CV. `submissions/alcohol_tree.csv` has not been submitted.
- **Depth sweep** (ad-hoc, scratch script; fixed depth and leaf size with the same nested cut points):

  | max depth | leaves | QWK |
  |---|---:|---:|
  | 1 | 2 | 0.362 |
  | 2 | 4 | 0.407 |
  | **3** | **8** | **0.417** |
  | 4 | 10-16 | 0.415-0.416 |
  | 5-6 | 13-38 | 0.409-0.415 |
  | 8-10 | 17-58 | 0.409-0.418 |
  | unlimited (one leaf per alcohol value) | 58 | 0.413 |

  Alcohol takes only 60 distinct values. Depth 2 finds the three whole-number steps; depth 3 adds the 12.65 split
  (+0.009); every further split fits noise. Class-6 recall stays at about 31% at every depth.
- **Takeaway:** an 8-leaf tree on alcohol ties LightGBM on the same folds and beats the all-feature tree on 5/5
  folds. In rules: below 10% -> 5, 10-11% -> 6, 11-12% -> 7, 12-12.65% -> 8, above that -> 7.

### E38: configuration search for the alcohol-only tree and isotonic regression (2026-12-14)
- **Goal:** check whether the E34 tree (depth 3, min leaf 100) and the E36 isotonic fit are the best settings of
  their families, or whether a different size, or an isotonic fit that may drop at the top, does better.
- **Setup:** `src/alcohol_search.py`. The E34 protocol (cut points on 4-fold inner OOF scores), but the outer CV is
  repeated with seeds 2026-2028, giving 15 folds.
  - **Tree, 104 settings:** depth 1-8 or unlimited x min leaf 1-800; max leaf nodes 3-24 x min leaf 25/100/400;
    cost-complexity pruning (alpha 1e-4 to 2e-3) x min leaf 1/50.
  - **Isotonic, 24 settings:** alcohol floored to a grid (none, 0.1, 0.2, 0.25, 0.5, 1.0) x a cap (none, 12.5, 12.65,
    13.0). With a cap, the isotonic fit uses wines up to the cap, and wines above it get their training mean. This
    lets the prediction fall above the cap, which plain isotonic regression cannot do.
  - **Scored two ways:** each setting's mean over the 15 folds, and nested selection, where every outer fold picks
    the setting with the best inner QWK. Only the nested score is an honest estimate.
- **Results** (`results/alcohol_search_{configs,folds,selection}.csv`, `figures/alcohol_search.png`):

  | model | QWK (15 folds) | vs E34 tree | folds better / worse |
  |---|---:|---:|---|
  | best fixed tree (depth 3, min leaf 1 or 100) | 0.4172 | 0.0000 | |
  | E34 tree (depth 3, min leaf 100) | 0.4172 +/- 0.009 | | |
  | E36 isotonic (raw, no cap) | 0.4165 | -0.0007 | |
  | best fixed isotonic (floor 0.2, cap 12.65) | 0.4189 | +0.0018 | 10 / 5 |
  | nested: tree | 0.4189 +/- 0.011 | +0.0017 +/- 0.004 | 10 / 3 |
  | **nested: isotonic** | **0.4208 +/- 0.011** | **+0.0037 +/- 0.003** | **12 / 1** |
  | nested: tree or isotonic | 0.4197 | +0.0025 | 10 / 3 |

  - **Trees:** depth 3 is best; with min leaf 1 to 200, the depth-3 trees are the top 7 settings
    (0.4168-0.4172). Deeper trees fall to 0.413-0.416, and depth 1-2 or very large leaves to 0.36-0.413. The nested
    tree search picked 13 different settings across the 15 folds, so its +0.0017 is within noise.
  - **Isotonic:** the 12.65 cap adds about 0.0015-0.0025 at every floor grid. Coarse grids hurt: whole-number bins
    lose about 0.003, and 0.5 bins without a cap lose 0.010, because they blur the jump at 9.95-10.0%. Nested
    selection picked a 12.65 cap on 13 folds and 12.5 on 2.
  - **Caveats:** the 12.65 cap value comes from the E34 tree, which was fitted on all of train, so the search is not
    fully blind to it. The nested isotonic score is also above every fixed setting's mean, which points to some luck
    in which setting each fold picked. A fair estimate of the gain is about +0.002.
  - **Settings chosen on all of train** (5-fold OOF, seed 42): the tree with max 5 leaves and min leaf 100, and
    isotonic on whole-number bins with the 12.65 cap. Both score 0.4214 OOF (optimistic) and give the same rule as
    E34: below 10% -> 5, 10-11% -> 6, 11-12% -> 7, 12-12.65% -> 8, above 12.65% -> 7.
  - `submissions/alcohol_tree_best.csv` and `submissions/alcohol_isotonic_best.csv` are byte-identical to
    `alcohol_tree.csv` (S5), so neither needs submitting.
- **Takeaway:** the E34 tree was already the best tree. Isotonic regression catches up, and slightly passes it,
  only when it may drop above 12.65%. Both searches land on the same five rules as S5, which shows that the
  submitted rule was not a lucky pick of settings.

### E51: feature by feature, does anything separate the confused classes inside the alcohol zones? (2026-12-15)
- **Question:** E50's zone model uses all ten non-alcohol features at once. Could one useful feature, or a pair, be
  hidden in the noise of the rest?
- **Setup:** `src/zone_features.py` (about 1.5 minutes). E50's zones, on the wines of each zone's confused pair of
  classes: z56 5 vs 6, z10 5 vs 6 and 6 vs 7, z67 6 vs 7, z78 7 vs 8 and 6 vs 7, plus every wine as a reference. Per
  feature: in-sample AUC (higher class positive), Mann-Whitney p with Holm correction over the 11 features,
  standardised mean difference, and the 5-fold CV AUC of a small LightGBM classifier on the feature alone. The
  family-wise chance level is the 95th percentile over 1,000 label shuffles of the largest |AUC - 0.5| among the 11
  features. Also the CV AUC of all 45 pairs of non-alcohol features (with the best pair on shuffled labels as the
  chance level), of all ten and of all 11.
- **Results** (`results/zone_features_{single,pairs,summary}.csv`):

  | zone | pair | wines | best single (CV AUC) | best pair / chance | all 10 | alcohol in zone |
  |---|---|---|---|---|---:|---:|
  | z56 (< 10 %) | 5 v 6 | 4,757 / 2,815 | fixed acidity 0.522 | 0.527 / 0.516 | 0.525 | 0.506 |
  | z10 | 5 v 6 | 1,122 / 1,847 | residual sugar 0.526 | 0.526 / 0.514 | 0.521 | 0.493 |
  | z10 | 6 v 7 | 1,847 / 448 | citric acid 0.547 | 0.558 / 0.563 | 0.539 | 0.478 |
  | z67 (11-12 %) | 6 v 7 | 1,143 / 830 | volatile acidity 0.524 | 0.548 / 0.528 | 0.544 | 0.524 |
  | z78 (12-12.65 %) | 7 v 8 | 304 / 20 | residual sugar 0.611 | 0.672 / 0.618 | 0.481 | 0.623 |
  | z78 | 6 v 7 | 182 / 304 | pH 0.565 | 0.597 / 0.578 | 0.589 | 0.483 |
  | all wines | 5 v 6 | 6,307 / 6,059 | total SO2 0.546 | 0.560 / 0.511 | 0.579 | 0.657 |
  | all wines | 6 v 7 | 6,059 / 1,884 | pH 0.551 | 0.574 / 0.520 | 0.590 | 0.751 |

  Features that pass Holm p < 0.05 inside a zone:

  | zone, pair | feature | mean, lower / higher class | SMD | AUC |
  |---|---|---|---:|---:|
  | z56, 5 v 6 | pH | 3.318 / 3.328 | +0.09 | 0.525 |
  | z56, 5 v 6 | sulphates | 0.610 / 0.616 | +0.06 | 0.520 |
  | z10, 6 v 7 | pH | 3.332 / 3.305 | -0.23 | 0.435 |
  | z67, 6 v 7 | pH | 3.333 / 3.317 | -0.14 | 0.458 |
  | z78, 6 v 7 | pH | 3.336 / 3.300 | -0.30 | 0.419 |

  - **Nothing separates 5 from 6 under 10 % alcohol.** The best feature reaches CV AUC 0.522, and the best of 45 pairs
    0.527 against 0.516 for the best pair on shuffled labels. pH and sulphates pass Holm only because there are
    7,572 wines: the gaps are 0.01 pH units and 0.006 g/L (SMD under 0.1).
  - **pH is the one consistent signal, and only for 6 vs 7.** In all three zones that hold 6s and 7s, the 7s have lower
    pH (SMD -0.14 to -0.30, in-sample AUC 0.58 / 0.54 / 0.56 once flipped). The direction agrees across zones and
    with the all-wine comparison. It is small: CV AUC 0.51-0.57, and E50's z67 model, which had pH, gained nothing
    in QWK. E40 found no pH shape for quality overall; this is a 6-vs-7 effect inside an alcohol band.
  - **z78 7 vs 8 is too small to read.** It has 20 class-8 wines. The best pair (0.672) is close to its shuffled
    chance level (0.618), with a fold SD of about 0.13, and all ten features together score 0.48.
  - **Most of the global signal is alcohol in disguise.** Over all wines, total SO2 and pH separate 5 from 6 and 6 from 7
    (Holm p down to 1e-14), and all ten features reach CV AUC 0.58-0.59. Inside a zone the same features drop to
    0.52-0.54. Alcohol itself inside a zone is at chance (0.48-0.52), so the tree's cuts already capture it.
- **In QWK** (`src/zone_features_qwk.py`, about 6 minutes; `results/zone_features_qwk_{folds,summary}.csv`): for
  each zone and each non-alcohol feature alone (and all 10, as E50), a LightGBM regression on that zone's training
  wines replaces the tree's leaf mean inside the zone; cut points refitted per variant. Each variant has a shuffled
  control (its zone scores permuted among the zone's wines), so "feature gain" = QWK minus the shuffle's QWK is what
  the feature earns beyond spreading the zone's scores. E38 protocol, 15 folds; alcohol tree 0.4172.

  | zone | best feature | QWK | vs tree | folds better / worse | feature gain (vs shuffle) |
  |---|---|---:|---:|---|---:|
  | z56 (< 10 %), 5 v 6 | chlorides | 0.4181 | +0.0009 +/- 0.003 | 6 / 2 | +0.0013 |
  | z10 (10-10.95 %) | volatile acidity | 0.4174 | +0.0002 +/- 0.003 | 1 / 3 | +0.0006 |
  | z67 (11-12 %), 6 v 7 | residual sugar | 0.4177 | +0.0006 +/- 0.003 | 2 / 1 | +0.0003 |
  | **z78 (12-12.65 %)** | **pH** | **0.4224** | **+0.0052 +/- 0.003** | **13 / 2** | **+0.0044 (12 / 15)** |
  | z10 + z67 + z78 | pH in all three | 0.4188 | +0.0016 +/- 0.004 | 7 / 7 | +0.0025 |

  In z56, z10 and z67 every one of the 33 single-feature variants is within +/-0.0014 of the tree, and their feature
  gains are -0.0018 to +0.0021: noise. In z78, eight of eleven feature sets gain +0.0004 to +0.0026, but most of
  that is kept by their shuffles (the E50 spread effect). pH is the exception: +0.0044 beyond its shuffle.

  pH in z78 is the best of 45 variants, so it was checked on five fresh outer seeds (2029-2033, 25 folds, `--confirm`,
  `results/zone_features_qwk_confirm_{folds,summary}.csv`): **+0.0046 over the tree (20 better / 2 worse), feature
  gain +0.0031 (19 / 25 folds)**, against +0.0041 and +0.0020 for all ten features. The gain holds.

  What pH does in z78 (all of train, 557 wines, pH quintiles): mean quality is 6.51-6.66 for pH up to 3.41, then
  **6.27 above 3.41**, where 44 % are class 6 and 41 % class 7 (against 22-37 % class 6 below). It is the E51 6-vs-7
  pH effect: in the 12-12.65 % band, high-pH wines are more often 6s. The rule it adds is roughly "alcohol
  12-12.65 % and pH above about 3.4: one class lower".

  **Everything applied at once** (`--combined`, same 25 fresh folds, alcohol tree 0.4162,
  `results/zone_features_qwk_combined_{folds,summary}.csv`):

  | variant | QWK | vs tree | folds better / worse |
  |---|---:|---:|---|
  | every zone's best feature (z56 chlorides, z10 volatile acidity, z67 residual sugar, z78 pH) | 0.4181 | +0.0019 +/- 0.008 | 15 / 10 |
  | z56 + z10 + z67 only | 0.4163 | +0.0001 +/- 0.008 | 8 / 14 |
  | z78 pH only | 0.4209 | +0.0046 +/- 0.007 | 20 / 2 |

  The three other zones' best features add nothing on fresh folds (+0.0001, 8 / 14), and adding them to the pH rule
  costs 0.0027: they were the noise winners of their zones. Applying everything is worth less than the pH rule alone.
- **Takeaway:** in three of the four confused zones, no feature or pair of features gives a usable split, and no
  single feature moves QWK beyond noise; the 5-vs-6 confusion under 10 % alcohol is in the labels. The one exception
  is pH in the 12-12.65 % zone: +0.005 QWK over the alcohol tree, about 0.003-0.004 of it from pH itself, holding on
  fresh seeds. It touches about 4 % of the wines and is small next to fold noise (SD about 0.01), but it is
  explainable as one extra rule. **But see the correction below: against S5, which already predicts 8 for the
  whole band, the pH rule gains nothing.**
- **Submission** (`--submit`): the alcohol tree plus the z78 pH model, fitted on all of train, cut points from 5-fold
  OOF (seed 42): OOF QWK 0.4230 against 0.4168 for the tree alone. `submissions/alcohol_tree_ph.csv` differs from S5
  only in 128 of the 379 test wines at 12-12.65 % alcohol, all moved from 8 to 7 (pH 3.33-3.61; the 251 kept at 8 have
  pH 2.98-3.38). Every other prediction is identical to S5. Submitted as S8: **public LB 0.4441, -0.0018 against S5**.
- **Correction: the gain was against the wrong baseline** (`--vs-s5`, seeds 2029-2033, 25 folds,
  `results/zone_features_qwk_vs_s5_{folds,summary}.csv`). In most CV folds the tree's cut points put the
  12-12.65 % band in class 7 (class 8 in only 6 of 25 folds), while the S5 tree, fitted on all of train, puts it in 8.
  So the grid above measured "pH split vs band = 7", and most of the gain was moving the band's low-pH wines up to 8.
  Against S5's rule, with the band fixed:

  | band 12-12.65 % | QWK | vs all 8 (S5) | folds better / worse |
  |---|---:|---:|---|
  | all 8 (S5's rule) | 0.4200 | | |
  | split by pH (median of the zone score) | 0.4196 | -0.0004 +/- 0.003 | 13 / 12 |
  | as the CV tree predicts it (mostly 7) | 0.4162 | -0.0037 +/- 0.004 | 1 / 18 |
  | all 7 | 0.4152 | -0.0048 +/- 0.004 | 1 / 24 |

  The pH split adds nothing over S5. The real effect is "the band as 8", which S5 already has and S7 confirmed on
  the public LB (-0.0118 when removed). The S8 public result (-0.0018) fits this. A side finding: the CV protocol
  undervalues S5, because its folds mostly do not reproduce S5's class-8 band (about +0.004 in the 25 folds).

### E52: fix the CV protocol so the folds reproduce S5's class-8 band (2026-12-15)
- **Problem:** E51 (`--vs-s5`) found that in most E38 folds the alcohol tree's 12-12.65 % leaf is put in class 7,
  while S5 puts it in 8, and that "band = 8" is worth about +0.004. Diagnosis on the inner OOF scores of four folds:
  the cut points from `fit_thresholds` put the top cut at 6.50-6.82, above the band's leaf values (6.48-6.56). An
  exhaustive search over the top cut alone finds 6.37-6.41, which puts the band in 8 and raises the inner OOF QWK by
  0.004-0.005. Nelder-Mead starts from the class-frequency quantiles (class 8 is 1.4 % of wines, the band 3.7 %), and
  with a tree's few distinct scores QWK is flat between leaf values, so it never pushes a cut past one. S5 got its
  band from a lucky start.
- **Fix:** `fit_thresholds_cd` in `src/common.py`: `fit_thresholds`, then exact coordinate descent. Each cut point in
  turn moves to the best midpoint between distinct scores that lies between its neighbours (an 800-point quantile
  grid for continuous scores), until no move helps. It never scores below `fit_thresholds` on the data it is fitted
  on. `fit_thresholds` is unchanged, so every logged experiment still reproduces.
- **Setup:** `src/cv_protocol_fix.py` (about 20 seconds). The E38 protocol (15 folds, cut points from 4-fold inner OOF
  scores) with both fitters on the same folds and inner scores. Models: the alcohol tree in S5's configuration (depth
  3, min leaf 100), isotonic on alcohol (cap 12.65) and `lgbm_reg`. Then S5's final pipeline (5-fold OOF on all of
  train, seed 42) with each fitter.
- **Results** (`results/cv_protocol_fix_{folds,summary}.csv`):

  | model | QWK, old fitter | QWK, fixed fitter | gain | folds better / worse | folds with the band in class 8, old / fixed |
  |---|---:|---:|---:|---|---|
  | alcohol tree | 0.4166 +/- 0.011 | **0.4207** +/- 0.011 | +0.0041 +/- 0.005 | 11 / 0 | 3 / 14 |
  | isotonic, cap 12.65 | 0.4186 +/- 0.010 | **0.4211** +/- 0.010 | +0.0025 +/- 0.003 | 9 / 1 | 6 / 15 |
  | `lgbm_reg` (11 features) | 0.4194 +/- 0.011 | **0.4206** +/- 0.010 | +0.0012 +/- 0.003 | 8 / 3 | 7 / 13 |

  The inner OOF gains (+0.0038, +0.0026, +0.0016) carry over to the held-out folds almost one for one, so the fixed
  fitter finds better cut points rather than overfitting them.

  S5's final pipeline: with the old fitter the top cut is 6.618 and the band is class 7 (all 379 band wines differ
  from S5). With the fixed fitter the top cut is 6.415, OOF QWK 0.4214 against 0.4168, and the test predictions are
  **identical to S5** (0 of 10,000 differ).
- **Takeaway:** the CV protocol now reproduces S5. The fixed fitter gains most for the step-function models (tree
  +0.004, isotonic +0.0025) and least for LightGBM's continuous scores (+0.001). After the fix the alcohol tree,
  isotonic and `lgbm_reg` tie at 0.4206-0.4211. Earlier comparisons between a tree or isotonic model and LightGBM
  (E34-E51) used the old fitter and undervalued the step-function models by 0.002-0.004. Comparisons within one
  model family are unaffected. S3 (`lgbm_reg`) was built with the old fitter; refitting its cut points with
  `fit_thresholds_cd` was expected to be worth about +0.001 in CV.
- **S3 rebuilt** (`src/ensemble.py --models lgbm_reg --write single:lgbm_reg --tag cd --fitter cd`): on the full OOF
  scores of `lgbm_reg` the fixed fitter returns exactly the old cut points (5.074, 5.163, 5.587, 5.958, 6.411; OOF QWK
  0.4228), so the test predictions are identical to S3 and nothing needs resubmitting. With continuous scores
  Nelder-Mead already found the optimum on all of train; it only stuck on some smaller fold training sets. In
  `ensemble.py`'s 5-fold nested CV the fixed fitter scores 0.4203 against 0.4215 (`results/ensemble_cv_cd.csv`), and in
  E52's 15 folds +0.0012. Both are noise.

### E53: where the alcohol tree loses QWK, and whether the costly mistakes can be told apart (2026-12-16)
- **Question:** which of S5's mistakes cost the most QWK, and can any feature separate the wines behind them? This
  includes the classes S5 never predicts (3 and 4) and the 3-4-class misses (true 3 predicted 7, true 4 predicted 8).
- **Setup:** `src/tree_error_analysis.py` (under a minute). S5's pipeline (depth-3 tree on alcohol, min leaf 100,
  cut points by `fit_thresholds_cd` on 5-fold OOF scores, seed 42) gives OOF predictions on train: QWK 0.4214. QWK's
  disagreement term is the sum of (true - predicted)^2, so a wine's cost is its squared distance. "QWK if fixed" sets
  a group's wines to their true class. It is an oracle bound: the expected-agreement term moves too, so the gains do
  not add up. The feature tests are as in E51 (AUC, SMD, Mann-Whitney, and a chance level from 1,000 label shuffles
  for the best of 11 features), plus a logistic regression on the 10 non-alcohol features (CV AUC).
- **Results** (`results/tree_error_{cells,zones,classes,distance,bins_34,features}.csv`):

  Cost by confusion cell (largest first):

  | true -> predicted | wines | share of cost | QWK if fixed |
  |---|---:|---:|---:|
  | 6 -> 5 (under 10 % alcohol) | 2,815 | 22 % | +0.111 |
  | 5 -> 7 (2 off, 11-12 %) | 384 | 12 % | +0.058 |
  | 6 -> 7 | 1,215 | 10 % | +0.001 |
  | 5 -> 6 | 1,123 | 9 % | +0.060 |
  | 7 -> 5 (2 off) | 220 | 7 % | +0.048 |
  | 6 -> 8 (2 off) | 182 | 6 % | +0.008 |
  | 4 -> 7 (3 off) | 80 | 6 % | +0.035 |
  | 3 -> 7 (4 off) | 19 | 2 % | +0.017 |

  Cost by alcohol zone:

  | zone (S5 class) | wines | wrong | share of cost | cost per wine | QWK if fixed |
  |---|---:|---:|---:|---:|---:|
  | < 9.975 % (5) | 8,108 | 41 % | 36 % | 0.55 | +0.215 |
  | 9.975-10.95 % (6) | 3,647 | 49 % | 21 % | 0.73 | +0.161 |
  | 10.95-11.95 % (7) | 2,499 | 67 % | 29 % | 1.44 | +0.125 |
  | 11.95-12.65 % (8) | 557 | 96 % | 12 % | 2.76 | +0.010 |
  | >= 12.65 % (7) | 189 | 57 % | 2 % | 1.31 | +0.008 |

  By distance: 1 off, 6,215 wines, 50 % of the cost; 2 off, 1,022 wines, 33 %; 3 off, 202, 15 %; 4 off, 26, 3 %. By
  true class: every 3 and 4 is wrong, as are 90 % of the 8s. These three classes are 5 % of the wines and 25 % of the
  cost (8.4, 3.5 and 3.6 per wine, against 0.5-0.9 for 5-7).

  - **The largest cost is the 5/6 overlap under 10 % alcohol:** 22 % in one cell, cheap per wine but 8,108 wines.
    E51 found no feature that separates these classes.
  - **The most expensive zone per wine is 11-12 %:** it predicts 7, so its 5s are 2 off and its 3s and 4s 3-4 off. It
    holds 17 % of the wines and carries 29 % of the cost.
  - **Some cells are costly but should stay as they are.** The class-8 band (2.76 per wine) gains only +0.010 if
    fixed, and 6 -> 7 (10 % of the cost) only +0.001. Correcting them squeezes the predictions toward the middle, and
    the expected-agreement term loses about what the disagreement term gains. This is why QWK cut points spread
    the classes (S7: the 8 band is worth 0.0118 on the public LB).

  **Classes 3 and 4 have no alcohol zone.** Their share is 3-5 % in every 0.3-0.5 % alcohol bin from 9 % to 12 %
  (1.5 % at 12-12.65 %). Their mean alcohol (3: 10.3 %, 4: 10.2 %) is above that of class 5 (9.8 %) and level with
  class 6 (10.3 %), which is the wrong way round for a staircase. The lowest leaf mean (5.34) is far above any cut
  that could give 3 or 4. Against 5+6 inside the E50 zones, no feature passes the chance level (best |AUC - 0.5|
  0.026-0.053 against chance 0.049-0.087), and the logistic regression scores 0.45-0.52.

  **The far misses, at the same alcohol:**

  | comparison | wines (bad / good) | features beyond chance | logistic, 10 features |
  |---|---|---|---:|
  | 3 vs 7, where S5 predicts 7 | 19 / 912 | none (chance +/-0.19) | 0.43 |
  | 4 vs 8, where S5 predicts 8 | 7 / 20 | none (chance +/-0.35) | 0.66 |
  | 3+4 vs 7+8, alcohol >= 10.95 % | 106 / 1,314 | pH (3.344 / 3.310, AUC 0.58), alcohol (11.57 / 11.70 %) | 0.54 |

  The misread 3s have the alcohol of the 7s (11.58 % against 11.51 %), and the misread 4s that of the 8s (12.30 %
  against 12.36 %). For 4 vs 8 the gaps look large (pH 3.46 / 3.29, SMD -1.3; volatile acidity 0.61 / 0.47; total
  SO2 20 / 31), but with 7 class-4 wines none passes the chance level. Pooled, pH passes: at high alcohol, the 3s and
  4s have higher pH.
- **Takeaway:** the QWK cost sits where the classes overlap on alcohol (5 vs 6 under 10 %, 5/6 vs 7 at 11-12 %) and
  in the rare classes. None of it can be separated with these features: classes 3 and 4 look like 5s and 6s, and the
  far misses look like the 7s and 8s they are mistaken for. The one repeated signal is pH (higher pH, lower class at
  high alcohol; also E51's 6 vs 7). It is about 0.3 SD and, per E51, does not beat S5. The oracle bounds show what a
  perfect model would gain, not what these features can reach. No change to the picks.

### E54: manual rules from the odd-looking 6 -> 5 wines, then the same for every mistake cell (2026-12-16)
- **Question:** the wines behind S5's mistakes may have unusual chemistry. If a wine S5 calls 5 is unusual on features that
  tend to appear together, does re-labelling it 6 recover QWK, and does the same idea work for the other mistake cells?
- **Setup:** `src/manual_rules_65.py` and `src/manual_rules_cells.py` (under a minute each). S5's OOF predictions as in
  E53 (QWK 0.4214). A feature is "outside the band" when a wine's value is below the 5th or above the 95th percentile of
  the wines whose true class is the predicted class (for 6 -> 5: the 6,307 true 5s). Band edges come from the training
  folds only (S5's 5 folds). The percentile check, co-occurrence counts and triples were exploratory, run on all of
  train; the rules were chosen from them, so the numbers below are if anything optimistic. A rule re-labels a wine S5
  predicts as c; QWK change is measured on the full OOF set.
- **Results** (`results/manual_rules_65.csv`, `results/manual_rules_cells.csv`):

  **The 6 -> 5 wines look like ordinary 5s.** Per feature, the 2,815 wrongly predicted 6s have a median percentile of
  49-56 among true 5s, and 7.5-11 % fall outside the band (10 % is chance). Wines with 4+ features outside: 69, against
  about 29 expected if independent. The excess comes from correlated features, not a subgroup:

  | pair outside together | wines | expected if independent | ratio |
  |---|---:|---:|---:|
  | free SO2 + total SO2 (same side) | 98 | 19 | 5.3x |
  | fixed acidity + citric acid (same side) | 100 | 25 | 4.1x |
  | citric acid + density | 59 | 30 | 2.0x |
  | fixed acidity + pH (opposite sides) | 46 | 25 | 1.9x |

  The other pairs sit at 0.6-1.6x. The top triples all contain a linked pair: fixed acidity + citric acid + density
  33 wines (12x), + sulphates 20, free + total SO2 + volatile acidity or density 12 each. The largest is 1.2 % of the
  2,815 wines. The same check on the 19 true 3s predicted 7 and the 80 true 4s predicted 7 found about chance (medians
  30-72, 5-16 % outside the band, as many wines with 2+ outside as expected).

  **Manual rules on 6 -> 5** (S5 predicts 5, flip to 6; 8,107 wines, 34.7 % are truly 6, 58.7 % truly 5):

  | rule | flagged | truly 6 | truly 5 | QWK change |
  |---|---:|---:|---:|---:|
  | fixed acidity and citric acid both high | 104 | 45 | 50 | -0.0006 |
  | free and total SO2 both high | 125 | 36 | 78 | -0.0026 |
  | free and total SO2 both low | 182 | 59 | 116 | -0.0046 |
  | fixed acidity high and pH low | 46 | 20 | 24 | -0.0003 |
  | citric acid and density both high | 31 | 12 | 19 | -0.0006 |
  | any of these | 445 | 150 | 267 | -0.0086 |
  | 3+ features outside the band | 420 | 141 | 254 | -0.0079 |
  | 4+ features outside | 100 | 38 | 56 | -0.0018 |
  | 5+ features outside | 27 | 7 | 19 | -0.0005 |

  (Two rules, fixed acidity + citric acid both low and volatile acidity high + citric acid low, flag nothing: many 5s
  have citric acid 0, so the 5th percentile is 0.) 2+ features outside flags 1,529 wines and costs -0.0322.

  **The same count rule on every cell** (3+, 4+, 5+ outside the band of the predicted class, flip to the true class t;
  cells with 15 or more wines, 48 variants). 41 lower QWK. The 7 that raise it do so by +0.0001 to +0.0003, with 1-38
  wines flipped (6 -> 7 at 4+/5+, 6 -> 8 at 4+/5+, 7 -> 8 at 4+/5+, 5 -> 8 at 5+). One wine moves QWK by about 0.0002, so
  these are noise. Flipping wines predicted 5, 6 or 7 to the far classes 3, 4 or 8 at 3+ costs -0.02 to -0.07, because
  the flagged wines are mostly of the predicted class (true 5s: 254 of 420 flagged).

  **Flagging the wrong 5s without naming the true class.** Of the 8,107 wines S5 predicts as 5, 3,351 (41.3 %) are wrong:
  84 % of them true 6s, 6.9 % true 4s, 6.6 % true 7s, 1.4 % true 8s, 1.1 % true 3s. Flagging a wine with k+ features
  outside the band of true 5s (band from training folds only) does not find them:

  | flag if k+ features outside | flagged | wrong among flagged | share of all wrong 5s caught | wrong rate among unflagged |
  |---|---:|---:|---:|---:|
  | 1+ | 4,154 | 41.0 % | 50.9 % | 41.6 % |
  | 2+ | 1,529 | 39.6 % | 18.1 % | 41.7 % |
  | 3+ | 420 | 39.5 % | 5.0 % | 41.4 % |
  | 4+ | 100 | 44.0 % | 1.3 % | 41.3 % |
  | 5+ | 27 | 29.6 % | 0.2 % | 41.4 % |

  The wrong rate is 40-42 % in the flagged and unflagged groups at every k, and the count's AUC for wrong vs right is
  0.494. The 44 % at 4+ is 100 wines (standard error about 5 points). The count-by-count wrong rate (42, 42, 40, 38, 49,
  30 % for 0-5 outside) has no trend. This follows from the mix above: most wrong 5s are 6s, which look like ordinary
  5s on every feature. This part was run as a one-off query and has no script or results file.
- **Takeaway:** being unusual on many features, or on a correlated pair, does not make a wine more likely to belong to
  the neighbouring class: the flagged wines are about as often true 6 as the unflagged ones (34 % against 34.7 %) and
  are mostly true 5s. The clusters are chemistry (free SO2 inside total SO2, acids moving together), not hidden
  mislabelled groups. This is the E51/E53 result seen from the wine side: no feature separates the costly mistakes.
  No change to the picks.

### E55: anomaly detectors fitted on the true 5s, scoring the wines S5 predicts as 5 (2026-12-16)
- **Question:** E54 found that the wrong 5s do not look unusual feature by feature. Does a model of what a 5 looks like,
  taken over all 10 non-alcohol features at once, find them?
- **Setup:** `src/gmm_anomaly_5.py` and `src/unsup_anomaly_5.py` (under a minute each). S5's pipeline as in E53, same 5
  folds. In each fold, each detector is fitted on the true-5 wines of the training part (standardise, then Yeo-Johnson)
  and scores the held-out wines S5 predicts as 5 (8,107 wines in all, 3,351 wrong = 41.3 %). A higher score means more
  anomalous. Detectors: Gaussian mixture (1-6 components by BIC; 5-6 chosen), isolation forest, local outlier factor
  (k=20), one-class SVM (rbf), Mahalanobis distance (classical and robust MCD), mean distance to the 10 nearest true 5s,
  PCA reconstruction error (4 components), and the largest absolute z-score over features. Checks: AUC for wrong vs
  right, the wrong rate among the top 10 % flagged, and QWK if the flagged wines are re-labelled 6.
- **Results** (`results/gmm_anomaly_5.csv`, `results/unsup_anomaly_5.csv`):

  | detector | AUC, wrong vs right | wrong rate, top 10 % flagged | share of wrong 5s caught |
  |---|---:|---:|---:|
  | Gaussian mixture | 0.504 | 39.3 % | 9.5 % |
  | isolation forest | 0.500 | 39.8 % | 9.6 % |
  | local outlier factor | 0.503 | 40.9 % | 9.9 % |
  | one-class SVM | 0.498 | 40.0 % | 9.7 % |
  | Mahalanobis, classical | 0.501 | 40.1 % | 9.7 % |
  | Mahalanobis, robust (MCD) | 0.500 | 38.8 % | 9.4 % |
  | kNN distance | 0.505 | 40.2 % | 9.7 % |
  | PCA reconstruction | 0.504 | 41.2 % | 10.0 % |
  | max abs z-score | 0.501 | 40.2 % | 9.7 % |

  By true class (AUC against the true 5s, 7 detectors range): true 6 0.498-0.504; true 4 0.503-0.523; true 7
  0.484-0.524; true 3 0.445-0.520 (37 wines); true 8 0.511-0.555 (47 wines). Flipping the top q % of the Gaussian
  mixture's flags to 6 costs QWK at every q:

  | top q % flagged | wines | wrong among flagged | true 6 | true 5 | QWK change |
  |---|---:|---:|---:|---:|---:|
  | 1 | 82 | 35.4 % | 23 | 53 | -0.0020 |
  | 5 | 406 | 37.0 % | 115 | 256 | -0.0099 |
  | 10 | 811 | 39.3 % | 254 | 492 | -0.0172 |
  | 20 | 1,622 | 41.6 % | 547 | 947 | -0.0307 |
  | 30 | 2,432 | 41.2 % | 837 | 1,429 | -0.0487 |

  **Bug fixed along the way:** `PowerTransformer` alone turned density (range 0.9906-1.0037) into a constant, which made
  the covariance singular. Both scripts standardise first. The first Gaussian mixture run, before the fix, gave AUC
  0.506 and the same conclusion.
- **Takeaway:** all nine detectors sit at AUC 0.50, and the top 10 % flagged catches about 10 % of the wrong 5s, which
  is random picking. The true 6s, 84 % of the wrong 5s, have an AUC of 0.50 against the 5s for every detector, so they
  lie inside the density of the 5s on all 10 features at once. This is E54's feature-by-feature result under nine
  definitions of "unusual". No change to the picks.

### E56: contrastive embeddings of the wines S5 predicts as 5 (2026-12-16)
- **Question:** can a learned embedding separate the wrong 5s where the raw features and the anomaly detectors of E54
  and E55 could not?
- **Setup:** `src/contrastive_5.py` (a few minutes on CPU). Same wines, folds and flag as E55. In each fold an MLP
  encoder (10 -> 64 -> 64 -> 16, L2-normalised) is trained for 60 epochs on the training-part wines that S5 predicts as
  5, with the 10 non-alcohol features (standardised, Yeo-Johnson). Two objectives, 2 seeds each, averaged:
  supervised contrastive (SupCon, positives are wines of the same true quality, temperature 0.1) and self-supervised
  (SimCLR / NT-Xent, positives are two views of one wine, made with Gaussian noise 0.3 and 20 % feature masking, no
  labels). Held-out wines are scored by the share of non-5 among their 25 nearest training wines in embedding space
  (kNN), and by a logistic regression on the embedding. Controls: the same two scorers on the raw features, and a
  regularised LightGBM classifier on the raw features. The target is "wrong" (true class != 5).
- **Results** (`results/contrastive_5.csv`):

  | model | AUC, wrong vs right | wrong rate, top 10 % flagged | AUC, true 6 vs true 5 |
  |---|---:|---:|---:|
  | raw features, kNN | 0.518 | 42.2 % | 0.516 |
  | raw features, logistic | 0.526 | 44.6 % | 0.528 |
  | raw features, LightGBM | **0.537** | 46.6 % | 0.535 |
  | SupCon, kNN | 0.518 | 43.6 % | 0.518 |
  | SupCon, logistic | 0.517 | 44.6 % | 0.516 |
  | SimCLR, kNN | 0.517 | 42.5 % | 0.514 |
  | SimCLR, logistic | 0.523 | 45.7 % | 0.524 |

  The kNN scores come in steps of 1/25, so the top-10 % cut flags more than 10 % of the wines when scores tie (SupCon
  kNN: 14.7 % of the wrong wines caught).
- **Takeaway:** the embeddings do not beat the raw features. SupCon and SimCLR give AUC 0.517-0.523 against 0.526 for
  the raw logistic and 0.537 for the raw LightGBM. A supervised model on the raw features finds a faint signal (AUC
  0.537, 46.6 % wrong in the top 10 % against 41.3 % overall), too weak to correct predictions with. Contrastive
  training reshapes what the features already hold; it does not add information. This is E51's result (5 vs 6 is not
  separable from the other features) reached a third way. No change to the picks.

### E57: how confident is S5 when it predicts 5 and is wrong? (2026-12-16)
- **Question:** does S5's own output tell the wrong 5s from the right ones?
- **Setup:** `src/s5_confidence.py`. S5 is a depth-3 regression tree on alcohol, so it has no class probability. Its
  confidence is the leaf score (the mean quality of the training wines in the leaf), the distance of that score to the
  cut points (5.316, 5.318, 5.669, 6.065, 6.415), and the class mix of the wines in the leaf. OOF scores as in E53.
- **Results** (`results/s5_confidence.csv`): S5 predicts 5 for 8,107 wines, all with alcohol below 9.975 %; 3,351
  (41.3 %) are wrong.

  | | right 5s (4,756) | wrong 5s (3,351) |
  |---|---:|---:|
  | mean score | 5.381 | 5.381 |
  | score std | 0.014 | 0.014 |
  | mean alcohol | 9.51 % | 9.51 % |

  By score band (6 equal-size groups):

  | score band | wines | truly 5 | truly 6 | true 4 or lower | true 7 or higher |
  |---|---:|---:|---:|---:|---:|
  | 5.324-5.376 | 2,000 | 58.0 % | 35.2 % | 3.1 % | 3.6 % |
  | 5.376 | 1,566 | 57.4 % | 36.3 % | 3.3 % | 3.0 % |
  | 5.379 | 1,566 | 59.4 % | 34.2 % | 2.9 % | 3.4 % |
  | 5.387 | 1,292 | 59.7 % | 33.7 % | 3.5 % | 3.1 % |
  | 5.389 | 1,505 | 59.2 % | 33.9 % | 3.8 % | 3.1 % |
  | 5.424-5.478 | 178 | 59.0 % | 33.1 % | 4.5 % | 3.4 % |

  Among the wrong 5s: 2,815 are true 6s (84.0 %), 232 true 4s (6.9 %), 220 true 7s (6.6 %), 47 true 8s (1.4 %), 37 true
  3s (1.1 %).
- **Takeaway:** the score gives no sign of a mistake. Right and wrong 5s have the same score (5.381, std 0.014) and the
  same alcohol, and the wrong rate is 41-43 % in every band. The score is 0.06 above the 4/5 cut and 0.29 below the 5/6
  cut for all of them. The only confidence S5 has is the leaf's class mix: a predicted 5 is a 59 % chance of a 5 and a
  35 % chance of a 6, whichever wine it is. This is why E54-E56 find nothing: no feature, and no output of the model,
  separates the two. A different model's class probabilities (S3 or a multiclass classifier) were not checked. No
  change to the picks.

### E58: a random forest where every tree sees one feature, 3 on alcohol (2026-12-16)
- **Question:** if alcohol gets only a few trees and each other tree is limited to one of the nine next-ranked features
  (by TreeSHAP share, E15), does the forest use the other features better than a joint model does?
- **Setup:** `src/feature_forest.py` (under a minute). Each tree is a depth-3, min-leaf-100 regression tree (S5's settings)
  on a bootstrap sample and sees one feature. The score is the mean of the trees; QWK cut points are fitted on 4-fold inner
  OOF scores inside each outer training part (outer 5-fold, seed 2026). The nine features: total SO2, sulphates, free SO2,
  fixed acidity, chlorides, citric acid, volatile acidity, pH, density (residual sugar, 0.5 %, left out). Mean of 3 forest
  seeds; seed SD is 0.0003-0.0015.
- **Results** (`results/feature_forest.csv`, `results/feature_forest_folds.csv`):

  | forest | trees | QWK | vs 3 alcohol trees | folds better |
  |---|---:|---:|---:|---:|
  | 3 alcohol trees only (control) | 3 | 0.4207 | | |
  | **3 alcohol + 9 (one per feature)** | 12 | 0.4165 | -0.0042 | 0/5 |
  | 3 alcohol + 9 on randomly drawn features | 12 | 0.4165 | -0.0042 | 0/5 |
  | 3 alcohol + 27 (three per feature) | 30 | 0.3881 | -0.0326 | 0/5 |
  | 9 alcohol + 9 (alcohol weight 50 %) | 18 | 0.4209 | +0.0002 | 3/5 |
  | the 9 one-feature trees, no alcohol | 9 | 0.1042 | -0.3165 | 0/5 |
  | single alcohol tree (S5 recipe) | 1 | 0.4215 | +0.0008 | 3/5 |

- **Takeaway:** the other features do not help, and the more weight they get the worse it is: 0.4207 with none, 0.4165 at
  25 % of the trees (9 of 12), 0.3881 at 90 % (27 of 30). Averaging in a one-feature tree for a feature that carries almost no
  signal adds noise to the score, which moves wines across cut points. Raising alcohol's share back to 50 % restores
  the score to 0.4209, level with the control. The nine trees alone score 0.104, so together they hold little signal that
  is not alcohol's proxy. A forest of single-feature trees is a glass box (each tree is a step function of one feature),
  but it scores no better than the alcohol tree. No change to the picks.

### E59: seed bagging of the decision tree on alcohol (2026-12-16)
- **Question:** a tree is deterministic, so what does averaging many alcohol trees, each on its own bootstrap sample, do?
  Does it beat the single S5 tree?
- **Setup:** `src/alcohol_bagging.py` (under a minute). N bootstrap trees on alcohol only, scores averaged. Protocol as in
  E58 (outer 5-fold seed 2026, cut points from inner OOF scores of the same bagged model, mean of 3 bagging seeds).
  Grid: (depth, min leaf) in {(3,100) = S5's, (4,50), (6,50), (6,100)} x N in {1, 3, 10, 30, 100}. N = 1 here is one
  *bootstrap* tree; the S5 recipe (one tree on all rows) scores 0.4215 in this protocol (E58).
- **Results** (`results/alcohol_bagging.csv`, `results/alcohol_bagging_folds.csv`; QWK, with the number of distinct score
  values the model gives):

  | depth, min leaf | N=1 | N=3 | N=10 | N=30 | N=100 | distinct scores at N=100 |
  |---|---:|---:|---:|---:|---:|---:|
  | 3, 100 (S5's) | 0.4196 | 0.4207 | 0.4205 | 0.4214 | **0.4215** | 42 (N=1: 8) |
  | 4, 50 | 0.4193 | 0.4205 | 0.4208 | 0.4206 | 0.4204 | 46 |
  | 6, 50 | 0.4165 | 0.4189 | 0.4193 | 0.4194 | 0.4194 | 47 |
  | 6, 100 | 0.4170 | 0.4197 | 0.4210 | 0.4211 | 0.4208 | 45 |

  Against one bootstrap tree, bagging depth 3 gains +0.0020 at N=100 (5/5 folds); deeper trees gain more (+0.003 to +0.004
  at depth 6) but never pass depth 3.
- **Takeaway:** bagging repairs the noise of a bootstrap tree and nothing more. The bagged depth-3 forest (0.4215) equals
  the single S5 tree fitted on all rows (0.4215), and no setting is above it. Bagging smooths the 8 steps into about 40
  fine ones, so it is a less readable model with the same score. S5 stays as the glass box. No change to the picks. `submissions/alcohol_tree_bagged.csv` (`--submit`: 100 trees, fitted on all of train) predicts exactly the same class as S5 for all test wines (classes 5/6/7/8: 5,368 / 2,376 / 1,877 / 379), so it is not worth a submission.

### E60: do different models and different feature sets make the same mistakes? (2026-12-16)
- **Question:** the models all score 0.42. Do they get the same wines wrong? If not, an ensemble or a per-zone switch could help.
- **Setup:** `src/error_overlap.py` (modes `models`, `features`, `disagree`, `tree`, `hybrid`; prints only). Train OOF predictions
  (test labels are unknown), cut points from `fit_thresholds_cd` fitted on all OOF rows (the same small optimism for every model).
  Models: `lgbm_reg`, `cat_reg`, `ebm`, `rf_clf`, `clm_steps`, `ontram_hybrid_steps` from `oof/`, plus a CV alcohol tree (`models`
  mode: min leaf 50; `tree` and `hybrid` modes: min leaf 100, S5's). Feature test: the same LightGBM (E06 settings) on feature subsets.
- **Results:**
  - **Different models, same features:** QWK 0.4196-0.4232, accuracy 50.0-51.4 %. When one model is wrong the others are wrong on
    the same wine 97-99 % of the time (Jaccard of error sets 0.93-0.99). Across 7 models, 7,145 wines are right for all and 6,948
    wrong for all (independence would give about 110 all-wrong). When two models are both wrong they choose the same wrong class
    96-99 % of the time. Every model has the same error mix: 6->5 38 %, 5->6 15-16 %, 6->7 15-18 %, 7->6 6-7 %, 7->8 2-5 %.
    The wines all models get wrong carry 96 % of the squared-error cost. Classes 3, 4 and 8 are wrong for all models on 100 %,
    99.8 % and 88 % of wines; 5: 24 %, 6: 65 %, 7: 40 %.
  - **Same model, different features** (LightGBM, QWK / accuracy): all 11 features 0.4228 / 50.5 %; alcohol only 0.4214 / 50.2 %;
    alcohol + total SO2 0.4214; alcohol + sulphates + volatile acidity 0.4195; **no alcohol** 0.157 / 37.9 %; acids + pH only
    0.079; SO2 + sulphates + chlorides only 0.128. Every set with alcohol shares its errors (Jaccard 0.95-1.00; predictions agree
    on 96-100 % of wines). Sets without alcohol are a different, much worse model (Jaccard with all-features 0.41-0.46; they
    predict 3s and 4s). The no-alcohol model is right on 2,297 wines the full model misses and wrong on 4,196 it gets right.
  - **Wines where exactly one of full-LGBM / alcohol-only-LGBM is right:** 129 (full right) and 86 (alcohol-only right). They sit
    next to a cut (median distance to the nearest cut 0.03-0.04, against 0.16-0.17 for the rest) and have high alcohol (+1.4 to +1.7 SD). The
    net +43 wines is all in 12-13 % alcohol (81 gained, 30 lost; -8 elsewhere, spread over 9 bins). The biggest cell: 80 wines
    where the alcohol-only model says 8, the full model says 7 and the truth is 7. The full model's wins have lower fixed acidity (7.4 vs
    8.9), lower citric acid, higher pH (3.40 vs 3.30) and lower sulphates than its losses (p <= 0.002; alcohol, SO2, sugar, volatile acidity do not differ).
  - **Full LightGBM vs the alcohol tree** (S5 settings, CV): QWK 0.4228 vs 0.4214 (fold SD of the difference 0.0021; the tree wins 2 of 5
    folds), MAE 0.590 vs 0.598, predictions identical on 97.5 % of wines; 130 wines only LightGBM gets right, 86 only the tree. Same
    confusion matrix (6->5: 2,814 vs 2,815). Per-bin error is equal below 12 %. In 12-12.65 % the tree has 96 % error (it
    gives the band class 8) vs 83 % for LightGBM; above 12.65 % the tree has 57 % vs 70 % (189 wines).
  - **Hybrid** (tree or LightGBM per alcohol zone, whichever has the lower error): zones chosen on the other 4 folds, QWK 0.4226
    (squared error) / 0.4222 (0/1 error) against 0.4228 for LightGBM, mean per-fold gain -0.0001 / -0.0005. Zones chosen on all rows:
    0.4226 (optimistic). Which zones win changes from fold to fold, except 10-11 % and above 12.65 %. The hand rule "tree above
    12.65 %, LightGBM elsewhere" scores 0.4231 (+0.0004, bootstrap 95 % CI -0.0005 to +0.0015; 53 of the 189 wines differ).
- **Takeaway:** the model family does not matter, and the features only matter through alcohol. Every model that has alcohol
  makes the same mistakes, so there is no error pattern for an ensemble or a switch to exploit (E46-E47 agree). The 11-feature model
  differs from the alcohol tree by 0.0014 QWK, and all of it is acidity and pH sorting the high-alcohol band (E51, S8). Per-zone switching
  gains nothing once the zones are chosen without peeking. No change to the picks.

### E61: Weighted Kappa Loss (WKL) for the MLP (2026-12-16)
- **Question:** WKL is a differentiable QWK, so it trains for the competition metric directly. Does it beat the losses of E18 (MSE, CE,
  CORAL, SORD, EMD)?
- **Setup:** `src/wkl.py` (about 1 minute). The E18 network, preprocessing, optimiser, early stopping on 10 % of the rows (with the
  loss itself), nested-CV scoring and 10 seeds are reused from `src/ordinal_losses.py`. Loss: log(N / D), with N the soft expected quadratic
  disagreement and D its chance level from the batch (formula in the file). Variants: batch 512, batch 2048, and WKL + 0.5 CE.
- **Results** (`results/wkl.csv`, `results/wkl_summary.csv`; nested QWK, mean of 10 seeds; direct = the loss's argmax, no cut points):

  | loss | QWK with cuts | direct QWK | direct accuracy | 10-seed ensemble |
  |---|---:|---:|---:|---:|
  | WKL, batch 512 | 0.4110 | 0.4144 | 0.522 | 0.4124 |
  | WKL, batch 2048 | 0.4114 | 0.4141 | 0.522 | 0.4072 |
  | WKL + 0.5 CE | 0.4162 | 0.4133 | 0.527 | 0.4178 |
  | MSE (E18) | 0.4110 | 0.3175 | 0.530 | 0.4150 |
  | CE (E18) | 0.4133 | 0.3684 | 0.539 | 0.4145 |
  | EMD (E18, best of the others) | 0.4144 | 0.3677 | 0.539 | 0.4181 |
  | `lgbm_reg` (E06 protocol) | 0.4215 | | | |

- **Takeaway:** WKL does what it says on its own: its raw argmax scores 0.414 without any cut points (the other losses score 0.32-0.37
  that way), because it already optimises the decision for QWK and it predicts no 3, 4 or 8. Once QWK cut points are fitted it
  is no better than MSE (0.4110, level) and is below CE / SORD / EMD (0.413-0.415). The mixed loss WKL + CE is the best of the three at 0.4162
  (single seed SD 0.001) but sits under `lgbm_reg` (0.4215) and level with the E18 losses. The cut points repair the other losses'
  calibration, which is all WKL's direct loss buys. A bigger batch does not help (0.4114; its 10-seed ensemble is lower, 0.4072). No change to the picks.

### E62: LightGBM LambdaRank and XGBoost pairwise rankers as ordinal regressors (2026-12-16)
- **Question:** a ranker learns only the order of the wines, which is what QWK cut points need. Does (A) `LGBMRanker` with
  LambdaRank or (B) `XGBRanker` with `rank:pairwise` beat `LGBMRegressor`?
- **Setup:** `src/rankers.py` (about 5 minutes; installs `xgboost` 3.4.1 into the venv, not in `requirements.txt` yet). Rankers need
  query groups and the wines have none, so each fold's training rows are shuffled and cut into random groups of 200, 1,000 or
  6,000 rows (LightGBM allows at most 10,000 rows per query, so "one group" is impossible for 12,000 rows; XGBoost
  can do one group). Label gain for A: linear (0..5) or LightGBM's default 2^l - 1. B uses `lambdarank_pair_method="mean"`, 8 pairs per row.
  Same trees as `lgbm_reg` (E06: 800 trees, lr 0.01, 7 leaves; XGBoost: depth 3, min child weight 20). Protocol: 5-fold OOF, `fit_thresholds_cd` on 4/5 of the OOF
  rows, scored on the other 1/5 (outer seed 2026), mean of 3 model seeds.
- **Results** (`results/rankers.csv`, `results/rankers_summary.csv`):

  | model | QWK | SD over seeds | accuracy | agrees with `lgbm_reg` |
  |---|---:|---:|---:|---:|
  | `lgbm_reg` (reference; 0.4215 in the E06 protocol) | 0.4203 | 0.0004 | 0.506 | |
  | A LambdaRank, groups 200, linear gain | 0.4197 | 0.0013 | 0.505 | 97.9 % |
  | A LambdaRank, groups 200, default gain | 0.4205 | 0.0010 | 0.507 | 97.9 % |
  | A LambdaRank, groups 1,000, linear gain | 0.4195 | 0.0005 | 0.506 | 97.8 % |
  | A LambdaRank, groups 6,000, linear gain | 0.4162 | 0.0008 | 0.519 | 96.0 % |
  | B pairwise, groups 200 | 0.4196 | 0.0012 | 0.505 | 97.3 % |
  | B pairwise, groups 1,000 | 0.4189 | 0.0012 | 0.505 | 97.3 % |
  | B pairwise, one group | 0.4205 | 0.0003 | 0.504 | 97.2 % |

- **Takeaway:** neither ranker beats the regressor. They score 0.4189-0.4205, level with `lgbm_reg` at 0.4203 (the gaps are
  inside the +/-0.009 fold noise). Only the 6,000-row LightGBM groups are lower, at 0.4162, with higher accuracy and lower QWK:
  two huge groups make the rank loss focus on the extremes. Their scores are 0.987-0.993 correlated with the regressor's
  and the final classes agree on 97-98 % of the wines (seed-to-seed the regressor agrees with itself on 99.3 %). The
  rankers get about 100-145 wines right that the regressor misses, and miss about as many (107-136) that it gets right. That is the
  same set of hard wines as in E60, not a new pattern. The group size, the label gain and the XGBoost-vs-LightGBM choice change nothing. Ranking
  losses are a different route to the same ordering, so no change to the picks.

### E63: CV search of the alcohol tree with the fixed cut-point fitter (2026-12-16)
- **Question:** E38 searched the tree's settings with the old Nelder-Mead fitter. After E52 fixed the fitter, is depth 3 / min leaf 100
  still the best setting, and does a wider grid (split criterion, leaf counts) find a better one?
- **Setup:** `src/alcohol_search_cd.py` (10 seconds). E38's protocol (outer seeds 2026-2028 x 5 folds = 15 folds, cut points from 4-fold inner OOF scores) with
  `fit_thresholds_cd`. 81 settings: depth 2-6 / unlimited x min leaf 25-400 x criterion (squared error, absolute error), and max leaf nodes 4-10 x min leaf 50/100/200.
  Scored as each setting's mean outer QWK, and as nested selection (each outer fold picks the setting with the best inner QWK).
- **Results** (`results/alcohol_search_cd_configs.csv`, `results/alcohol_search_cd_selection.csv`):

  | | QWK (15 folds) | vs S5's setting |
  |---|---:|---:|
  | **S5 setting (depth 3, min leaf 100, squared error)** | 0.4211 +/- 0.011 | |
  | best of 81 settings | 0.4211 (the same tree: 5 or 6 max leaves, min leaf 100, give identical trees) | 0.0000 |
  | next best (5 leaves / leaf 50; depth 3 / leaf 50) | 0.4207 / 0.4205 | -0.0004 / -0.0006 |
  | deeper (depth 5-6, 9-10 leaves) | 0.4200-0.4203 | -0.0008 to -0.0011 |
  | nested selection | 0.4196 +/- 0.012 | -0.0015 +/- 0.0024 (better on 3 folds, worse on 8) |
  | absolute-error criterion, best (depth 2, min leaf 25) | 0.3748 | -0.0463 |
  | absolute-error criterion, worst (unlimited depth, min leaf 25) | 0.3256 | -0.0955 |

- **Takeaway:** S5's setting is the best of the grid, and no setting beats it on any fold. The nested search lands 0.0015 below it (it chose 10 different
  settings over the 15 folds), so tuning the tree's size does not help. The absolute-error criterion fails: its leaves hold medians, which are
  whole classes, so the scores have few distinct values and the cut points lose their freedom (the same effect as the median-like losses in E41). Confirms E38 under the
  fixed fitter (S5 = 0.4211 here, 0.4207 in E52). No change to the picks.

### E64: nested CV random search of LightGBM hyperparameters (2026-12-16)
- **Question:** E06's `lgbm_reg` settings (7 leaves, min leaf 100, lr 0.01, 800 trees, subsample 0.7, colsample 0.7, lambda 5) were chosen by hand.
  Does a systematic search find better ones?
- **Setup:** `src/lgbm_search.py` (about 2 minutes on 28 cores). 80 random settings + the E06 setting from a grid of lr {.005, .01, .02, .05}, trees {200, 400, 800, 1500}, leaves {3, 5, 7, 15, 31}, min leaf
  {20, 50, 100, 200, 400}, subsample {.5, .7, .9, 1}, colsample {.5, .7, 1}, lambda {0, 1, 5, 20, 50}. Outer 5-fold with seeds 2026 and 2027 (10 folds); each setting is scored in each outer training set by 4-fold inner OOF QWK
  (cut points from `fit_thresholds_cd`), refitted and scored on the held-out fold. Per-setting means are optimistic for the best of 81; nested selection (each fold picks its best inner setting) is the honest score.
- **Results** (`results/lgbm_search_configs.csv`, `results/lgbm_search_selection.csv`):

  | | QWK (10 folds) | vs E06 |
  |---|---:|---:|
  | E06 setting | 0.4213 +/- 0.007 | |
  | best of 81 (lr .005, 400 trees, 15 leaves, min leaf 100, subsample .9, colsample 1, lambda 1) | 0.4224 | +0.0011 (better on 8 of 10 folds) |
  | second best (lr .02, 200 trees, 5 leaves, min leaf 100) | 0.4223 | +0.0010 |
  | 6 of 81 settings above E06; the top 10 span | 0.4210-0.4224 | |
  | nested selection | 0.4216 +/- 0.008 | +0.0003 +/- 0.0028 (5 better, 5 worse) |
  | worst (lr .05, 1500 trees, 31 leaves) | 0.3378 | -0.0835 |

  - The inner score tracks the outer one (Spearman 0.97 over the 81 settings), so the ranking is stable, but the top is flat: the 10 best settings sit within 0.0014.
  - Nested selection picked 10 different settings in 10 folds.
  - The bad settings are the high-capacity ones: lr 0.05 with 800-1500 trees, or 31 leaves with min leaf 20-50 (0.34-0.36). The labels are noisy, so extra fitting
    only adds noise. The good ones stay low capacity (lr x trees from 2 to 8, 5-15 leaves, min leaf 100+).
- **Takeaway:** E06 was already at the flat top of the search: the best of 81 gains +0.0011, and the honest nested gain is +0.0003 +/- 0.0028, which is zero within noise. Tuning cannot be the route to a better
  score. LightGBM's ceiling is the same 0.42 as the alcohol tree's (E34, E63). Submitted the best setting as S11 (`lgbm_searched.csv`): public LB 0.4440, +0.0031 vs S3 and -0.0019 vs S5, both inside LB noise. No change to the picks.

### E65: XGBoost regression + optimised cut points + Optuna (the PS S3E5 1st place recipe) (2026-12-16)

- **Question:** the Playground S3E5 (wine quality, QWK) winner used a single "RAPIDS XGBoost" model: XGBoost regression, class cut points
  optimised for QWK, hyperparameters tuned with Optuna. Does that recipe beat `lgbm_reg` here?
- **Setup:** `src/xgb_optuna.py`. `XGBRegressor` (squared error, hist), Optuna TPE over n_estimators 100-2000, lr 1e-3-0.1, depth 2-8,
  min_child_weight 1-300, subsample 0.4-1, colsample 0.3-1, lambda 1e-3-100, alpha 1e-3-10, gamma 1e-3-5 (log scales where wide).
  Same nested protocol as E64: 10 outer folds (5-fold, seeds 2026/2027); in each outer training set a 60-trial study maximises
  inner 4-fold OOF QWK (`fit_thresholds_cd` cut points); the best trial is refitted and scored on the held-out fold. E06 LightGBM is scored on
  the same folds. GPU (`--gpu`, `device="cuda"`) works, but on 15k rows a CUDA fit takes 1.1 s vs 0.23 s on CPU, so the runs used the CPU
  (about 3 minutes for the nested search). RAPIDS cuDF does not run natively on Windows and would not help at this size anyway.
- **Results** (`results/xgb_optuna_folds.csv`, `results/xgb_optuna_trials.csv`):

  | | QWK (10 folds) |
  |---|---:|
  | XGBoost + Optuna, nested | 0.4204 +/- 0.008 |
  | E06 LightGBM, same folds | 0.4216 +/- 0.008 |
  | difference | -0.0012 +/- 0.0029 (4 better, 6 worse) |
  | Optuna's own inner score (optimistic) | 0.4244 |

  - Optuna overfits its own CV by 0.004 (inner 0.4244 vs outer 0.4204): with 60 trials on noisy labels it picks settings that
    win the inner folds by chance. The 10 picks vary widely (depth 3-8, 152-1296 trees, lr 0.0015-0.045), the same flat optimum as E64.
  - `--final` (150 trials on the standard 5 folds, 3 seeds): lr 0.003, 132 trees, depth 8, min_child_weight 48, alpha 3, gamma 1.3; OOF QWK
    0.4251 (optimistic). With lr x trees = 0.4 the score is shrunk towards the mean (cut points 5.53-5.86), but only the order matters for
    cut-point rounding. Writes `submissions/xgb_optuna.csv`: 97.2 % of test classes equal S3's, 96.9 % S5's, 98.3 % S11's; no class 3.
- **Takeaway:** the 1st place recipe gives the same 0.42 ceiling as every other model here (E06, E34, E64); the swap from LightGBM to XGBoost
  and the Optuna search add nothing in nested CV (-0.0012 +/- 0.003). `xgb_optuna.csv` is generated but not submitted. No change to the picks.

### E66: simple feature engineering guided by correlation (2026-12-16)
- **Question:** E15 tested one hand-picked ratio (sugar / fixed acidity). Do features built systematically from the
  correlation structure (ratios, sums and differences of correlated pairs, products of the features that track
  quality, or pruning one member of each correlated pair) add QWK?
- **Correlations** (all of train, `results/corr_features_corr.csv`). This is synthetic data: density and alcohol are
  uncorrelated here (unlike the UCI wines). The strong pairs are free / total SO2 (Pearson +0.71), volatile acidity /
  citric acid (-0.66), fixed acidity / citric acid (+0.61), citric acid / pH (-0.45) and fixed acidity / pH (-0.41).
  With quality (Spearman) only alcohol matters (0.39); next are total SO2 (-0.09), sulphates (0.06) and residual sugar
  (0.04). Every other feature is within +/-0.04.
- **Setup:** `src/corr_features.py` (about 40 s on 28 cores). Feature sets added to the 11 inputs:
  - `pairs` (15 columns): for each pair with |r| > 0.4, z_a + z_b, z_a - z_b and a ratio.
  - `chem` (4): bound SO2 (total - free), free / total SO2, total acidity (fixed + volatile + citric), fixed / volatile
    acidity. Also each one alone.
  - `target` (9): pairwise products of the four features most correlated with quality, and alcohol / each of the other three.
  - `prune`: drop the member less correlated with quality from each pair with |r| > 0.6 (free SO2, volatile acidity,
    fixed acidity). Control: drop three random non-alcohol features.

  Each added set has a shuffled control (every new column permuted), as in E15: an extra column changes LightGBM's
  column sampling, so a set has to beat its shuffled copy. Two models: `lgbm_reg`, and a linear model that cannot build
  ratios or products itself (Ridge on standardised features + E11's three alcohol steps). E15 Q3 protocol: OOF scores
  on the standard 5 folds, cut points nested in StratifiedKFold(5, seed 2026), 6 seeds. Then `--confirm` re-ran the
  candidates on fresh splits (seeds 2029-2033, each with its own OOF folds, outer folds and model seed; 25 outer folds).
- **Results** (`results/corr_features_{runs,summary}.csv`, `results/corr_features_confirm_{runs,summary}.csv`;
  "vs shuffled" = QWK minus the shuffled control, for `prune` minus the random drop):

  | model | variant | QWK | vs base | vs shuffled | confirm: vs base | confirm: vs shuffled |
  |---|---|---:|---:|---:|---:|---:|
  | `lgbm_reg` | base | 0.4197 | | | (0.4194) | |
  | | + pairs (15) | 0.4203 | +0.0006 | +0.0031 | | |
  | | **+ chem (4)** | 0.4212 | +0.0015 +/- 0.0016 (19 / 11 folds) | +0.0014 | +0.0010 +/- 0.0025 | **+0.0004** |
  | | + bound SO2 | 0.4204 | +0.0006 | +0.0010 | +0.0011 | +0.0004 |
  | | + free / total SO2 | 0.4205 | +0.0008 | -0.0006 | +0.0002 | +0.0002 |
  | | + total acidity | 0.4202 | +0.0005 | -0.0003 | | |
  | | + fixed / volatile acidity | 0.4202 | +0.0004 | +0.0001 | | |
  | | + target (9) | 0.4190 | -0.0008 | +0.0005 | | |
  | | prune (3 dropped) | 0.4181 | -0.0017 | +0.0002 | | |
  | linear | base | 0.4169 | | | (0.4162) | |
  | | + pairs | 0.4179 | +0.0010 | +0.0019 | | |
  | | + chem | 0.4181 | +0.0013 | +0.0018 | +0.0002 | -0.0005 |
  | | **+ free / total SO2** | 0.4181 | +0.0012 (4 / 5 folds) | +0.0020 | -0.0001 | **-0.0001** |
  | | + target | 0.4163 | -0.0005 | -0.0000 | | |
  | | prune | 0.4157 | -0.0011 | -0.0003 | | |

  - **No set survives fresh folds.** In the main grid the best candidates were `chem` for LightGBM (+0.0014 beyond its
    shuffle) and free / total SO2 for the linear model (+0.0020; the linear model is deterministic, so its 6 seeds are
    one split and "24 / 6 folds" is really 4 / 5). On 25 fresh folds they fall to +0.0004 and -0.0001. They were the
    winners of about 20 variants on one split.
  - Within `chem`, no single feature carries the set's gain: each one alone is within +/-0.001 of its shuffle.
  - The 15-column `pairs` set looks good against its shuffle (+0.0031) only because 15 noise columns hurt LightGBM
    (-0.0025). Against the base it is +0.0006.
  - Pruning correlated features costs 0.0017, the same as dropping three random ones (0.0019). The correlated members
    are not redundant noise to remove, and they are not useful either: they cost about what any three features do.
  - Products and ratios of the features that correlate with quality (`target`) add nothing. Apart from alcohol, those
    correlations are 0.04-0.09, and alcohol's effect is a step function of alcohol alone (E34, E36), which no product
    with another feature improves.
- **Takeaway:** correlation-guided feature engineering does not move QWK, for the tree model or the linear one. That
  matches E15 (sugar / acid ratio = its shuffle), E21 (alcohol interactions) and E51 (pairs inside the alcohol
  zones): the ten non-alcohol features carry almost no signal, so rearranging them cannot add any. No change to the picks.

### E67: majority (mode) vote over the base models (the PS S3E5 3rd place recipe) (2026-12-16)
- **Question:** the Playground S3E5 3rd place solution took the final classes of 6 public notebooks and kept, per row, the
  most frequent class (one notebook counted twice; tiny class weights 1.01-1.06 only broke ties, towards the middle
  classes). Does a mode vote over our base models beat the best single model?
- **Setup:** `src/mode_vote.py`, all 31 models in `oof/` with an `oof_score`. Outer 5-fold of `ensemble.py` (seed 2026):
  in each outer fold every model gets its own cut points on the 4/5 fitting rows and predicts classes on the held-out
  1/5; the vote combines those classes, so no held-out label is used. Voter sets: all 31, top-k (k = 3, 5, 7, 9, 15)
  ranked by QWK on the fitting rows, and a hand-picked "diverse" 9 (one or two per family). Rules: mode with ties to
  the more common class (the S3E5 rule), mode with ties to the median vote, and the median class.
- **Results** (`results/mode_vote_cv.csv`, `results/mode_vote_agreement.csv`):

  | voter | nested-CV QWK | rows that differ from `lgbm_reg` |
  |---|---|---|
  | top-5 | **0.4225** +/- 0.008 | 1.7 % |
  | top-7 | 0.4224 +/- 0.009 | 1.8 % |
  | `single:lgbm_reg` | 0.4215 +/- 0.009 | - |
  | top-3 | 0.4214 | 2.0 % |
  | top-9 | 0.4210 | 1.9 % |
  | diverse 9 | 0.4196 | 2.4 % |
  | top-15 | 0.4192 | 2.7 % |
  | all 31 | <= 0.4170 | - |

  - The three vote rules agree within 0.0002 (S3E5 also found that `scipy.stats.mode` gave the same result as their
    weighted mode).
  - More voters is worse: the weak models (CLM, ONTRAM, MCC) start to outvote the good ones.
  - Held-out classes of CatBoost, RF, EBM, CLM-steps and the ordinal forests agree with `lgbm_reg` on 95-97 % of wines;
    only the MLP is lower (84 %), and it is weaker.
- **Takeaway:** the best vote is +0.0010 over `lgbm_reg`, about half the seed-to-seed SD of 0.0018 (E13), and it changes
  only 1.7 % of the classes. The S3E5 vote worked because its six inputs were very different models; ours agree on
  almost every wine. Not submitted; no change to the picks.

### E68: six model families on all 11 features, together (2026-12-16)
- **Question:** do CatBoost, LightGBM, an MLP, a decision tree, ridge regression and XGBoost, all on the 11 features,
  make different mistakes, and does an ensemble of the six beat `lgbm_reg`?
- **Setup:** `src/six_families.py`. Existing OOF: `cat_reg`, `lgbm_reg`, `mlp_face` (11 -> 30 -> 20 -> 5 -> 1, no step
  inputs). New OOF on the same base folds (`base_models.run_cv`): `xgb_reg` (E65's `--final` Optuna parameters, tuned
  on all train rows, so slightly optimistic), `ridge` (StandardScaler + RidgeCV, alphas 1e-3..1e3) and `dtree_all`
  (DecisionTreeRegressor, depth 6, min leaf 100, set a priori). Error analysis on held-out classes (cut points from the
  other 4/5, outer seed 2026). Blends: `ensemble.py --models cat_reg lgbm_reg mlp_face dtree_all ridge xgb_reg --tag
  six_families` (avg, NNLS, hill; no probabilistic members, so no tutz / stack_lr) and the E67 majority vote.
- **Results** (`results/six_families_{summary,pairs}.csv`, `results/ensemble_cv_six_families.csv`):

  | | nested-CV QWK |
  |---|---|
  | NNLS of the six | **0.4217** +/- 0.009 |
  | `lgbm_reg` | 0.4215 +/- 0.009 |
  | `xgb_reg` | 0.4207 |
  | `cat_reg` | 0.4200 |
  | hill | 0.4198 |
  | avg | 0.4191 |
  | majority vote | 0.4189 |
  | `dtree_all` | 0.4126 |
  | `ridge` | 0.4015 |
  | `mlp_face` | 0.3850 |

  - NNLS weights (all rows, z-scored scores): LightGBM 0.13, CatBoost 0.10, XGBoost 0.06, tree 0.06, MLP 0.01, ridge 0.
  - **Boosted models:** LightGBM / CatBoost / XGBoost agree on 95-97 % of wines; when one is wrong the other is wrong
    96-97 % of the time and picks the same wrong class 97-98 % of the time; score residuals correlate at 0.99.
  - **MLP, tree, ridge vs the boosted models:** agreement 84-92 %, P(wrong | LightGBM wrong) 0.88-0.93, same wrong class
    92-95 %, residual correlation 0.94-0.97.
  - **All six:** 6,037 wines wrong for every model (independent errors would give about 209) and 6,034 right for every
    model (independent: about 262). An oracle that always picks a right model would reach 59.8 % accuracy against 51.6 %
    for the best single model, but nothing in the features says which model to trust.
  - Of the 7,007 wines all three boosted models get wrong, the MLP gets 9.3 % right, the tree 4.7 %, ridge 4.1 %. They
    lose more than that on the wines the boosted models get right.
- **Takeaway:** six families, one set of mistakes. NNLS gives the three weak members almost no weight and lands level
  with `lgbm_reg` (+0.0002). Same conclusion as E06, E08 and E60. Not submitted; no change to the picks.

### E69: does the MLP make the same mistakes as the tree and boosted models? (2026-12-16)
- **Question:** E68's MLP was the most different member. Is that a different error pattern or just a weaker model?
- **Setup:** `src/mlp_vs_trees.py` (prints only). Held-out classes as in E68 for `mlp_face`, `mlp_face_wide` (2 x 64 +
  alcohol step inputs, E27), `lgbm_reg`, `cat_reg`, `xgb_reg`, `rf_clf` and `dtree_all`. Blend: `ensemble.py --models
  lgbm_reg mlp_face_wide --tag lgbm_mlpwide`.
- **Results:**

  | vs the tree / boosted models | agreement | P(MLP wrong \| tree wrong) | same wrong class |
  |---|---|---|---|
  | `mlp_face` (QWK 0.385) | 82-85 % | 0.87-0.89 | 91-93 % |
  | `mlp_face_wide` (QWK 0.414) | 91-96 % | 0.93-0.97 | 96-98 % |
  | for scale: LightGBM vs CatBoost | 97 % | 0.97 | 98 % |

  - `mlp_face` disagrees more because it is worse: where it and `lgbm_reg` disagree it is right on 882 wines and
    LightGBM on 991.
  - `mlp_face_wide` and `lgbm_reg` disagree on 708 wines, and 187 of them (47 % of that band) are in 12-12.65 % alcohol,
    against 3-5 % of wines below 11.5 %. LightGBM sends the band to 8, the MLP keeps it at 7: the biggest cell is 174
    wines with truth 7, MLP 7, LightGBM 8. LightGBM predicts 361 eights (204 true), the MLP 68.
  - So on the disagreements the MLP is right more often (336 vs 176 wines), yet it scores lower on QWK (0.414 vs 0.4215):
    QWK rewards the extra 8s despite the misses (the same trade-off as S5's 12-12.65 % -> 8 rule, S7).
  - Blend `lgbm_reg` + `mlp_face_wide` (`results/ensemble_cv_lgbm_mlpwide.csv`): NNLS 0.4208, hill 0.4203, avg 0.4199,
    all below `lgbm_reg` alone.
- **Takeaway:** the MLP learns the same alcohol curve and makes the same mistakes as the trees. Its one systematic
  difference, fewer 8s in the 12-12.65 % band, is the choice that QWK penalises, so it cannot help an ensemble. No
  change to the picks.

### E70: a gate tree that chooses between the alcohol tree and the total-SO2 tree (2026-12-16)
- **Question:** the alcohol tree and a total-SO2 tree are right on different wines (only the alcohol tree right
  33.5 %, only the SO2 tree right 20.1 %, both right 16.7 %; oracle QWK 0.66). Can a tree that sees alcohol, total SO2
  and both trees' predicted labels learn which one to believe?
- **Setup:** `src/gate_tree.py`. Base trees: depth 3, min leaf 100, one feature each; OOF scores from the base folds,
  cut points fitted on each outer training set, so the gate sees predicted labels (not scores). Gate =
  DecisionTreeClassifier, target "SO2 tree's label is closer to the truth than the alcohol tree's" (ties -> alcohol
  tree); the output is the chosen tree's label. Inputs: full (alcohol, total SO2, both labels), labels only, raw only;
  weighted (by |squared-error difference|) or unweighted. Depth 1-4 and min leaf 50-400 chosen by 4-fold inner CV.
  Scored on 3 x 5 outer folds over the OOF rows.
- **Results** (`results/gate_tree_summary.csv`, `_folds.csv`, `_leaves.csv`; QWK, 15 folds):

  | model | QWK | vs alcohol tree | folds better / worse | SO2 tree used on |
  |---|---:|---:|---:|---:|
  | alcohol tree | 0.4215 | 0 | | |
  | SO2 tree | 0.1079 | -0.314 | 0 / 15 | |
  | oracle (pick the better label per wine, not a model) | 0.6622 | +0.241 | 15 / 0 | |
  | gate, full inputs, unweighted | 0.4169 | -0.0046 | 0 / 2 (13 equal) | 1.8 % |
  | gate, labels only / raw only, unweighted | 0.4165 / 0.4163 | -0.005 | 0 / 2 | 1.7-1.9 % |
  | gate, full inputs, weighted | 0.3493 | -0.0722 | 0 / 15 | 15.7 % |
  | gate, labels only / raw only, weighted | 0.3482 / 0.3475 | -0.073 / -0.074 | 0 / 15 | 15.6-16.0 % |

  - The unweighted gate almost never routes (depth about 1.3, SO2 tree on 2 % of wines): no input predicts when the
    SO2 tree is closer. In 13 of 15 folds it equals the alcohol tree.
  - The weighted gate has a real signal in squared error: one leaf (total SO2 <= 62.5, alcohol-tree label >= 7,
    SO2-tree label >= 6, 2,369 wines) cuts MSE from 1.66 to 0.81 in sample. But that is shrinking 7s and 8s towards 6,
    which QWK penalises: held-out QWK falls 0.07 on 15/15 folds.
  - **Chance check** (ad hoc script, not saved): the "only the SO2 tree is right" share is 20.09 % for the real tree
    and 20.41 % +/- 0.22 with its labels shuffled (same class mix). The tree predicts 6 for 63 % of wines, so it is
    right whenever the truth is 6 and the alcohol tree says 5 or 7 (86 % of those wines are 6s). Its accuracy (36.8 %)
    is below always-6 (40.4 %), but its QWK is 0.106-0.110 against 0.0005 shuffled: accuracy hides the ordinal signal.
  - **The SO2 tree is not empty:** corr(score, quality) = 0.108, and lower total SO2 goes with higher quality (E40).
    But inside each alcohol band the correlation is only 0.02-0.06 (-0.035 above 12 %), so most of it is shared with
    alcohol (the two features correlate at -0.18).
- **Takeaway:** the SO2 tree learned a weak, real, ordinal signal (QWK 0.11, one-feature trees: alcohol 0.42, fixed
  acidity 0.08, sulphates 0.06, pH about 0). Which wines it alone gets right is chance level, so a gate has nothing to
  select on, and the oracle's 0.66 is only the best-of-two ceiling of two weakly related predictors. Routing by squared
  error is worse than not routing (it shrinks 7s and 8s towards 6). No change to the picks.

### E71: polynomial regression, and the mean of every feature per quality label (2026-12-16)
- **Question:** E35 fitted polynomials to alcohol alone. Does a polynomial of all 11 features (squares, cubes and
  pairwise products, which a linear model cannot build itself) catch curvature or interactions that the plain linear
  model misses, and does it make different mistakes from the trees?
- **Setup:** five short scripts, run in this order.
  - `src/feature_by_label.py`: every feature z-scored on all of train, then its mean per quality label
    (`figures/feature_by_label_zscore.png`; `figures/feature_by_label.png` is an earlier min-max-scaled version of the
    same plot).
  - `src/poly_total_so2.py`: quality ~ polynomial of z-scored total SO2 (the second-largest mover in that plot),
    degrees 1-6, `KFold(5, seed 2026)` (`figures/poly_total_so2.png`).
  - `src/poly_all_features.py`: StandardScaler -> PolynomialFeatures(d) -> OLS for d = 1, 2, 3 (11, 77 and 363 terms)
    and Ridge for d = 3, the whole pipeline fitted inside each fold of `StratifiedKFold(5, seed 2026)`; cut points
    fitted on each fold's training predictions. Ridge alpha 30,000 was picked from a sweep on the same folds, so that
    row is slightly optimistic.
  - `src/poly_oof.py`: degree-1 OOF scores on the base folds (`oof/poly1.npz`), then `ensemble.py --models lgbm_reg
    poly1 --tag lgbm_poly1`.
  - `src/poly_vs_trees.py` (prints only): held-out classes as in E68 / E69 for degree 1, ridge degree 3, `lgbm_reg`
    and `dtree_all`.
- **Results:**
  - **Mean z-score per label.** The standard error of a class mean is 0.11 SD for class 3 (n = 87) and 0.07 SD for
    class 8 (n = 204).

    | feature | 3 | 4 | 5 | 6 | 7 | 8 |
    |---|---:|---:|---:|---:|---:|---:|
    | alcohol | +0.16 | -0.01 | -0.42 | +0.08 | +1.05 | +0.68 |
    | total SO2 | -0.07 | -0.05 | +0.13 | -0.06 | -0.22 | -0.23 |
    | largest of the other nine | +0.20 (citric acid) | +0.12 (residual sugar) | -0.06 (sulphates) | +0.07 (pH) | -0.12 (pH) | +0.14 (sulphates) |

    - Alcohol is the only feature that moves more than 0.25 SD between labels, and it is not monotone at the ends:
      class 3 sits above classes 4-6, and class 8 sits 0.37 SD below class 7 (about 5 standard errors). On alcohol the
      rare classes look like middle classes, which is why every model gets 0-1 % of the 3s and 4s right and why 8 is
      hard (E17, E53).
    - Total SO2 is the second mover (+0.13 for class 5, -0.22 for classes 7 and 8), as in E40 and E70.
    - Every other feature stays within about +/-0.2 SD, and the largest values are in classes 3 and 8, whose means are
      the noisiest.
  - **Total SO2 alone:** CV R^2 0.0104 at degree 1, 0.0073-0.0112 at degrees 2-5 and -4.07 at degree 6. The line is
    -0.084 quality per SD (SD 23.9 mg/L). Degrees 1 and 2 overlap in the figure; the degree-3 upturn lies beyond
    z = 5, where there are 3 wines (one at z = 10.1), and degree 6 extrapolates wildly on them. Same as E40: a straight
    line, about 1 % of the variance.
  - **All 11 features** (`results/poly_all_features.csv`):

    | model | terms | CV R^2 | RMSE | QWK |
    |---|---:|---:|---:|---:|
    | OLS, degree 1 | 11 | 0.163 | 0.741 | **0.4045** |
    | OLS, degree 2 | 77 | 0.163 | 0.740 | 0.3981 |
    | OLS, degree 3 | 363 | -0.008 | 0.812 | 0.3703 |
    | Ridge (alpha 30,000), degree 3 | 363 | 0.119 | 0.760 | 0.3832 |

    - Squares and pairwise products add 0.0005 R^2 and cost 0.006 QWK. Degree 3 overfits (R^2 below zero), and a ridge
      strong enough to tame it still loses 0.02 QWK against the straight line.
    - Degree 1 matches the Ridge baselines: 0.4050 in E44, 0.4015 under the ensemble protocol in E68.
  - **Blend with `lgbm_reg`** (`results/ensemble_cv_lgbm_poly1.csv`, nested CV): `lgbm_reg` 0.4215 +/- 0.009, hill
    0.4198, NNLS 0.4193, avg 0.4159, degree 1 alone 0.4010 +/- 0.010. Every blend is below LightGBM alone.
  - **Mistakes against the trees** (`poly_vs_trees.py`; QWK and accuracy on held-out classes):

    | model | QWK | accuracy | agrees with `lgbm_reg` | P(wrong \| `lgbm_reg` wrong) | same wrong class |
    |---|---:|---:|---:|---:|---:|
    | `lgbm_reg` | 0.4217 | 50.8 % | | | |
    | `dtree_all` | 0.4126 | 51.6 % | | | |
    | degree 1 | 0.4024 | 51.3 % | 91.5 % | 0.93 | 95.3 % |
    | degree 3, ridge | 0.3848 | 49.6 % | 85.7 % | 0.90 | 92.2 % |

    Against `dtree_all` degree 1 agrees on 88.3 %, is wrong 91 % of the times the tree is wrong, and picks the same
    wrong class 94.5 % of the time.
    - Degree 1 is more accurate than LightGBM (51.3 % vs 50.8 %) and still 0.019 lower on QWK. The difference is the
      class mix: it predicts 3,112 sevens (1,884 true) and no 8; LightGBM predicts 2,849 sevens and 361 eights.
      Accuracy on true 7s is 61.8 % vs 52.9 %, on true 8s 0 vs 5.4 %.
    - The gap is at the top of the alcohol range. Below 11.5 % the two are within 3 points of accuracy in every
      alcohol band; above it degree 1 is ahead: 38.1 % vs 32.2 % at 11.5-12 %, 54.9 % vs 25.8 % at 12-12.65 % and
      43.4 % vs 31.2 % above 12.65 %. Mean quality peaks in the 12-12.65 % band (6.51, n = 399, against 6.27 above
      12.65 %, n = 189). The trees model the band as a step and send much of it to 8 (S5 all of it); a model linear
      in alcohol ranks the wines above 12.65 % higher still, so it cannot single the band out, and the cut-point
      fitter gives no wine class 8.
    - Same pattern as the MLP (E69) and the isotonic probe (S7): more right answers in the top band, lower QWK.
- **Takeaway:** a polynomial of the features is a linear model with more ways to overfit: degree 2 adds nothing,
  degree 3 overfits, and degree 1 is the Ridge baseline. It makes the same mistakes as the trees, and its one systematic
  difference (no class 8, more 7s at the top of the alcohol range) is the trade-off that QWK penalises, so it cannot
  help a blend. The per-label means show why the feature set is exhausted: only alcohol moves, and it does not separate
  the rare classes from the middle ones. No change to the picks.

### Archived experiments

These 42 entries are kept verbatim in [WRITEUP_ARCHIVE.md](WRITEUP_ARCHIVE.md). They are superseded or
side branches that did not change the picks; the E-numbers cited in this file and in `src/` still refer to them.

| # | experiment | takeaway |
|---|---|---|
| E01 | single-model baselines | tuning the cut points adds 0.08-0.13 QWK, far more than the choice of model. |
| E02 | base learners from Buczak, Horn & Pauly (2025) | the heavily regularised forests beat the E01 LightGBM, and the CLM comes last. |
| E03 | OSOA score optimisation with QWK as the objective | optimising the scores adds nothing once the cut points are tuned for QWK afterwards. |
| E04 | ensembles, first pass | the best ensemble gains only about 0.001 over the best single model, which is within noise. |
| E05 | regularisation sweep | shallow, heavily regularised LightGBM gains about 0.01. |
| E07 | public leaderboard check | public scores are about 0.02 above CV for every file, which probably comes from the public split. |
| E09 | ONTRAM (ordinal neural network transformation models) | ONTRAM does not compete with the trees on QWK: best (GAM) 0.4121, level with EBM and 0.009 below `lgbm_reg`; its odds ratios are model parameters, not post-hoc. |
| E11 | alcohol step features for the linear, EBM and GAM models | the step structure is real, and it matters most for the model that is most interpretable: a proportional-odds model with 14 coefficients is now within 0.005 QWK of the best tree model. |
| E12 | ONTRAM hybrid, a shape network for alcohol and linear terms for the rest | once alcohol has its step structure, the CLM + steps is about as good as any interpretable model, 0.005 below LightGBM. |
| E14 | two-stage model, the other 10 features first, then alcohol | forcing the other features to go first does not make them more useful. |
| E16 | feature effects class by class | splitting by class confirms that the problem is not hidden structure behind the 5-6 majority. |
| E17 | correcting the class imbalance | keep the unweighted model with QWK-fitted cut points; the rare labels are not recoverable from these 11 features. |
| E18 | ordinal loss functions: CORAL, distance-aware NLL, EMD | keep `lgbm_reg`; CORAL, distance-aware NLL and EMD do not beat MSE + cut points, and the loss does not change which features matter. |
| E19 | alcohol routing with class-specific models | this hierarchy does not solve the rare-class problem. |
| E20 | route class 5 first, then separate A from B with total sulfur dioxide | adding total sulfur dioxide to the A/B router does not help. |
| E21 | focused alcohol interaction tests | neither interaction improves QWK over its matched additive baseline. |
| E23 | shared score with router-specific thresholds | replacing branch classifiers with thresholds does not fix the main problem. |
| E24 | class-5/6 specialist after a six-class classifier | the direction is consistent (6/6 seeds and 24/30 folds), but the +0.00132 QWK gain is small, balanced accuracy barely changes, and the specialist is only marginally more accurate on the routed true 5/6 wines. |
| E25 | class 5 versus all other classes | the classifier finds roughly three quarters of class-5 wines, but nearly half of class 6 and class 4 are also labeled 5. |
| E26 | a single decision-tree regressor | a compact single tree is easier to inspect but gives up about **0.012 QWK** on average. |
| E27 | Keras MLP explained with FACE | FACE gives exact per-wine explanations of a network 0.007 below LightGBM; it tells the same story as TreeSHAP: the alcohol band decides quality. |
| E28 | the E27 MLP without alcohol | quality in this data is decided mainly by the alcohol band. |
| E29 | making the MLP use the other ten features alongside alcohol | the network does not neglect the other features: they carry little signal. |
| E30 | alcohol baseline + lambda x chemistry correction | a damped chemistry correction is the best MLP so far (0.4193, near the 0.4197-0.4215 LightGBM level). |
| E31 | is the E30 chemistry correction explainable feature by feature? | the correction can be explained only as "four small, consistent directions". |
| E32 | residual LightGBM, alcohol baseline + lambda x LightGBM correction | fitting the chemistry to the alcohol residual does not reach `lgbm_reg`, and neither do the E14 stacked models. |
| E33 | an ensemble of four LightGBM models split into alcohol-only and no-alcohol | splitting the features does not help. |
| E35 | linear and polynomial regression on alcohol alone | one coefficient on alcohol gives 0.416, about 0.005 below `lgbm_reg` under the ensemble protocol. |
| E36 | isotonic regression on alcohol alone | the best monotone function of alcohol is a staircase at whole numbers. |
| E37 | one tree per feature, then one tree on their outputs | given every feature's best one-feature tree, the final tree is the alcohol tree plus a pH split that decides 7 vs 8 for about 560 top-band wines. |
| E39 | class rebalancing for the alcohol-only tree and isotonic models | as in E17, rebalancing trades QWK for nothing. |
| E40 | does total SO2 (or pH) have a staircase like alcohol? | a straight line is the right model for total SO2, but it explains about 1 % of the variance and adds nothing once alcohol is known. |
| E41 | other losses for the alcohol-only tree and isotonic regression | any loss that leaves a continuous, mean-like score (MSE, CORAL, log loss, Brier) lands on the same staircase; median or integer losses do worse. |
| E42 | Confidence-Aware Learning (CE + Correctness Ranking Loss) on the alcohol-only models | the alcohol-only model is already calibrated and ranked by its groups' accuracy, so CAL changes nothing useful. |
| E43 | LinearSVR on alcohol alone | LinearSVR adds nothing over OLS on alcohol alone, and both stay below the isotonic step function. |
| E44 | HistGradientBoostingRegressor (alcohol only and all features), LinearSVR on all features | HGB is a drop-in replacement for LightGBM with the same score, and LinearSVR is a slightly better linear baseline than Ridge but still about 0.007 below the boosted models. |
| E45 | IsolationForest to flag likely-wrong predictions, with a fallback | there is no learnable "this prediction is likely wrong" signal to gate on. |
| E46 | VotingRegressor and VotingClassifier | equal-weight voting matches its best member within noise. |
| E47 | StackingRegressor of isotonic regression and `lgbm_reg` | stacking isotonic + `lgbm_reg` scores 0.4190-0.4200, level with `lgbm_reg` and below the 50/50 vote. |
| E48 | class-conditional IsolationForest on the chemistry without alcohol | a per-class IsolationForest on the chemistry without alcohol cannot tell right from wrong predictions (AUC 0.506). |
| E49 | the reverse of E48, predict from the chemistry and flag with alcohol | when the detector has the strong feature, it finds the errors, and the best fix is to hand every wine to a model of that feature. |
| E50 | re-predict the alcohol tree's confused zones from the chemistry without alcohol | the confusion the alcohol tree leaves is not something the other ten features can resolve. |

## 5. Key findings so far

1. **The noise ceiling is low.** Every reasonable model or ensemble scores 0.417-0.4215 in nested CV.
2. **Tuning the cut points decides QWK.** The same probabilities score 0.365 with argmax and 0.417 with
   expected class plus tuned cut points.
3. **Regularisation matters more than the choice of method.** Shallow LightGBM gains about 0.01, and forests
   need `min_samples_leaf` of about 20-40.
4. **The paper's conclusions hold here.** The CLM is the weakest model on wine, OSOA does not beat naive OF,
   and the Tutz joint ensemble is pulled down by its CLM member.
5. **Alcohol is the only strong signal** (Spearman 0.39, about 68% of SHAP importance). Volatile acidity's
   correlation with quality is about 0.
6. **Alcohol acts as a step function at whole-number values** (E08, E11, E12). This is visible in the SHAP plots,
   the EBM shape and the raw means (+0.33 to +0.38 quality at 10, 11 and 12 %, nothing at the half-integers).
   Within a band, alcohol has no effect (CLM slope -0.06, CI includes 0).
7. **The boosted models (LightGBM, CatBoost) agree.** Their scores are about equal and their SHAP importances
   are nearly identical, which makes the explanation robust to the choice of model.
8. **The interpretable-by-design models agree with SHAP** (E09). The ontram GAM curves, the SI-LS odds ratios
   and the tree SHAP all rank alcohol >> total SO2 > free SO2 / sulphates / fixed acidity.
9. **Proportional odds is too restrictive here** (E09). A complex intercept improves NLL by about 0.02 over
   every proportional-odds model, but it does not help QWK.
10. **A glass-box model and a post-hoc explanation agree feature by feature** (E10). EBM shape functions and
    LightGBM SHAP values correlate at 0.99 for alcohol and 0.95-0.96 for the next three features, and both rank
    the features the same way. They differ only in sparse tails.
11. **Only alcohol needs to be non-linear** (E12). One shape network for alcohol plus linear terms beats a full
    GAM. With the 3 step terms even alcohol can be linear: CLM + steps scores 0.4168, +0.013 over the plain CLM
    on 5/5 folds, and comes within 0.005 of LightGBM.
12. **The score is the alcohol band** (E13). floor(alcohol) alone scores 0.4187; the other 10 features add about
    0.003, the same size as the seed-to-seed spread of LightGBM (+/-0.0018). Shuffling any one of them costs at most
    0.0041. Classes 3, 4 and 8 cannot be separated from the middle classes and cause 25% of the QWK penalty.
13. **Stacking the other features first does not help** (E14). A model without alcohol mostly learns proxies for
    alcohol, which are redundant once alcohol is added; the two-stage models score 0.4163-0.4166, the alcohol-only
    level. A jointly fitted additive LightGBM (alcohol trees + other-feature trees, no interaction between them)
    matches `lgbm_reg` (0.4197) with 6x lower seed variance.
14. **Research questions** (E15):
    - Importance: alcohol first, then total SO2, sulphates and free SO2. The order past alcohol is not stable
      across methods (median Kendall tau 0.29).
    - Alcohol: it raises quality only up to about 12.5%. Wines above 13% (n = 43) score 0.5 lower, and the model
      reproduces a smaller drop.
    - Acidity x residual sugar: no interaction. The pairs rank #47-#55 of 55, the F tests give p >= 0.71, and the
      constrained models gain nothing. The real interactions are with alcohol, led by pH x alcohol.
    - Focused follow-up (E21): neither pH x alcohol nor citric acid x alcohol improves QWK over a matched additive
      model; their small edges over shuffled controls are inconsistent across seeds and folds.
15. **The rare classes look like ordinary wines** (E16). Mean alcohol by class is non-monotone (class 5 lowest,
    class 8 below class 7, class 4 indistinguishable from class 6). One-vs-rest AUC is 0.46 for class 3 and 0.52
    for class 4. At the 4|5 and 7|8 boundaries, the global model ranks the better class *lower* (AUC 0.35 / 0.38).
    Within 5-7, the global model already matches boundary-specific models.
16. **Rebalancing does not help** (E17). Class weights, SMOTE, balanced classifiers and a Frank & Hall ordinal
    decomposition all lower QWK (by 0.02 to 0.18), and none improves balanced accuracy. When rare classes are
    predicted at all, precision is at the base rate. The QWK-fitted cut points already handle the imbalance.
17. **Ordinal losses help a network, not the trees** (E18). In the same MLP, EMD and distance-aware NLL (SORD)
    beat MSE on 10/10 seeds (+0.003), and CORAL is no better than cross-entropy. The best MLP ensemble (0.4181)
    stays below `lgbm_reg` (0.4197). In LightGBM, SORD equals cross-entropy and squared error (0.4186). Squared
    error + QWK-fitted cut points is already QWK-aware.
18. **Alcohol routing does not recover the rare classes** (E19). The three-group hierarchy scores 0.3692 QWK,
    below the direct all-feature classifier (0.3763), and predicts none of classes 3, 4 or 8. The router and the
    branch models mostly choose each task's majority class.
19. **Total sulfur dioxide does not fix the alcohol router** (E20). Separating class 5 first, then using alcohol
    and total SO₂ for A/B routing, scores 0.3641 QWK. Group-B recall is 19.5%; the cascade still never predicts
    classes 3, 4 or 8.
20. **Focused alcohol interactions do not improve QWK** (E21). The pH x alcohol and citric acid x alcohol models
    do not beat their matched additive baselines, despite small and inconsistent gains over shuffled controls.
21. **Router-specific thresholds do not help** (E23). A shared regression score with E19/E20 group routing scores
    0.3752 / 0.3692, far below the same score with global thresholds (0.4193), and wins on no seed or outer fold.
22. **A class-5/6 specialist gives only a small gain** (E24). It adds +0.00132 QWK to the six-class classifier,
    but changes 5/6 recall by less than half a percentage point and still never predicts classes 3, 4 or 8.
23. **Class 5 is detectable but overlaps with other classes** (E25). The binary model has 73.7% class-5 recall
    and 59.0% precision at a 0.5 cutoff; it incorrectly labels 44.8% of class 6 and 49.2% of class 4 as class 5.
24. **A single interpretable tree trades QWK for interpretability** (E26). It scores 0.4057 QWK versus 0.4178 for
    LightGBM on paired nested-CV folds and wins 1 of 5. Its larger fold SD comes almost entirely from one bad fold
    (0.361 vs 0.409); on the other four folds it is within 0.008 of LightGBM.
25. **FACE confirms the alcohol staircase exactly on a neural network** (E27). A 64-64 MLP scores 0.4146 (0.007
    below `lgbm_reg`); FACE decomposes each prediction exactly and shows alcohol's contribution stepping at 10, 11
    and 12%, with the other ten features moving any prediction by about 0.03. The repository's 30-20-5 network
    scores only 0.3842 and dies on some seeds.
26. **Without alcohol a neural network scores 0.12** (E28), below LightGBM without alcohol (0.15). FACE shows it
    rebuilding alcohol from total sulfur dioxide (26% of attribution, 3.4 times its E27 weight); its score still
    has a rank correlation of 0.24 with alcohol, which it never sees.
27. **Constraining the MLP away from alcohol costs QWK** (E29). Alcohol dropout and a residual design keep the score
    (within 0.002 of E27). An attribution penalty and a capped alcohol branch cut alcohol's share to 22% and 9%,
    but lose 0.054 and 0.013 QWK, and the weight moves to the SO2 proxies.
28. **A damped chemistry correction is the best MLP** (E30). f(alcohol) + lambda x g(other ten), with lambda chosen
    by nested CV (about 0.7), scores 0.4193, 0.002 below `lgbm_reg`. The correction changes the class of 1% of wines,
    and the full correction (lambda = 1) overfits (0.4131).
29. **The correction's feature ranking is noise** (E31). Across 15 networks it is less stable than for networks
    trained on shuffled residuals, and attributions are only 1.03-1.26x the null. Only four directions are
    consistent: fixed acidity and free SO2 up, citric acid and total SO2 down.
30. **A residual LightGBM does not beat the joint model** (E32). Alcohol-only LightGBM + a damped correction scores
    0.4174-0.4178, below `lgbm_reg` on 5/5 folds. Allowing interactions in the correction adds 0.0004.
31. **Splitting LightGBM into alcohol-only and no-alcohol models does not help** (E33). The NNLS blend of the four
    models (regressor and classifier, each fitted twice) scores 0.4164, below `lgbm_reg` on 5/5 folds. It keeps the
    alcohol-only classifier and a small no-alcohol correction. Its exact SHAP gives alcohol 81% of the importance.
32. **A tree on alcohol alone ties LightGBM** (E34). Depth 3 and 8 leaves give 0.4183, against 0.4178 for
    `lgbm_reg` on the same folds and 0.4057 for the E26 tree on all features (worse on 5/5 folds). Deeper trees only
    fit noise. The figure `figures/alcohol_quality.png` shows why: mean quality is flat within each whole-number
    band and jumps between them.
33. **Shape doesn't matter for alcohol** (E35, E36). A straight line (0.4164; +0.36 quality per % alcohol),
    polynomials (0.4152-0.4171) and isotonic regression (0.4168, identical to the tree on every fold) all land at
    0.416-0.417. With one feature, the QWK cut points at 10% and 11% decide everything. That is the alcohol-only
    ceiling, 0.004-0.005 below the best model.
34. **Stacking one tree per feature under a final tree adds nothing** (E37). The final tree spends 99% of its error
    reduction on the alcohol score; its only class-changing split on another feature is pH, which decides 7 vs 8 at
    12-12.65% alcohol. It scores 0.4174, +0.0006 over the alcohol tree and below `lgbm_reg` on 5/5 folds.
35. **The five-rule alcohol tree is the best setting found** (E38). Among 104 tree settings, depth 3 ties for best
    (0.4172 over 15 folds). Isotonic regression gains only when it may drop above 12.65% (nested 0.4208, +0.0037 on
    12/15 folds, about +0.002 after allowing for luck). The tree and isotonic settings chosen on all of train both
    reproduce S5 exactly.
36. **Total SO2 is linear but weak, and pH is flat** (E40). Only alcohol has a staircase. Total SO2 is flat to
    45 mg/L and then slopes down; a straight line fits it as well as isotonic regression (out-of-fold R^2 0.011, against
    0.179 for alcohol), and most of that slope is shared with alcohol. Adding it to the alcohol model changes QWK by
    -0.0009 as a regression input and -0.0003 as a blend with a learned weight (w = 0.98 on alcohol); both are
    better on only 4/15 folds. pH has no trend (R^2 0.000).
37. **The loss does not matter for the alcohol models; the cut points do** (E41). CORAL, log-loss and Brier trees
    pick the same splits as the MSE tree (within 0.0002 QWK). Per-threshold isotonic fits (CORAL = calibrated
    probabilities) lose 0.0009. QWK-cost losses that predict integer classes or medians lose 0.05-0.12, because
    they leave the cut points too few score levels. The other losses only raise the no-cut-point QWK from 0.345 to
    0.365.
38. **Confidence-Aware Learning adds nothing to the alcohol models** (E42). CE + Correctness Ranking Loss changes
    QWK by at most +/-0.0007 for the leaf-logit tree and the monotone cumulative-logit model. A piecewise-constant
    model trained on CE already sets each group's confidence to that group's accuracy, so CRL has no ranking left to
    correct.
39. **An IsolationForest cannot find the wrong predictions** (E45). Its anomaly score has AUC 0.53 for "the alcohol
    tree is wrong". Replacing the flagged wines' predictions with a safer, runner-up or shifted class loses QWK on
    almost every fold; swapping them to an 11-feature boosted model is level with using that model everywhere.
40. **Voting does not beat its best member** (E46). The best equal-weight VotingRegressor (isotonic on alcohol +
    `lgbm_reg`, 0.4209) is +0.0016 +/- 0.004 over `lgbm_reg`, chosen from 15 votes. Linear members pull every vote
    down. Soft argmax and hard majority voting lose about 0.05; they never predict class 8.
41. **Stacking learns the 50/50 vote and scores lower** (E47). A StackingRegressor of isotonic + `lgbm_reg` puts
    about 0.49 / 0.51 weight on the two, yet scores 0.4190-0.4200 against 0.4209 for the plain vote. Cut-point noise
    of 0.001-0.002 is as large as any gain from combining the two models.
42. **A per-class IsolationForest on the chemistry without alcohol is at chance** (E48). One forest per quality class,
    scoring each wine against its predicted class, gives AUC 0.506 for "the alcohol tree is wrong". E45's 0.526 came
    from alcohol. Moving flagged wines to the neighbouring class their chemistry fits best loses QWK on 14-15 of 15 folds.
43. **The reverse gate finds errors but cannot beat alcohol alone** (E49). With a chemistry-only model (0.14) and one
    alcohol IsolationForest per class as the gate, flagged wines are wrong 77-82 % of the time and swapping them to
    the alcohol tree beats random swaps by up to +0.095. But the hybrid is below the alcohol tree on 15 / 15 folds at
    every flag rate: the best gate is to swap every wine.
44. **Correlation-guided feature engineering adds nothing** (E66). Ratios, sums and differences of the correlated
    pairs (free / total SO2, the acids, pH), wine chemistry features (bound SO2, free / total SO2, total acidity) and
    products of the features that correlate with quality gain at most +0.0004 over their shuffled controls on fresh
    folds, for LightGBM and for a linear model. Pruning one member of each correlated pair costs as much as dropping
    random features.
45. **A majority vote over the base models matches the best single model** (E67). The best vote (top-5 by fitting-row
    QWK) is +0.0010 over `lgbm_reg`, within seed noise, and changes 1.7 % of classes; adding more voters makes it worse.
46. **Six model families make one set of mistakes** (E68). CatBoost, LightGBM, XGBoost, an MLP, a decision tree and
    ridge, all on 11 features: 6,037 wines are wrong for all six against about 209 for independent errors. The best
    blend (NNLS, 0.4217) is level with `lgbm_reg`.
47. **The MLP differs from the trees only in the 12-12.65 % band** (E69). The wide MLP agrees with LightGBM on 95 % of
    wines; most disagreements are LightGBM's class 8 against the MLP's 7 in that band. The MLP is more accurate there
    but lower on QWK, and blending it with LightGBM loses 0.0007-0.0016.
48. **A gate between the alcohol tree and a total-SO2 tree has nothing to select on** (E70). Which wines the SO2 tree
    alone gets right is chance level (20.1 % vs 20.4 % with its labels shuffled); the unweighted gate keeps the alcohol
    tree on 98 % of wines, and a gate weighted by squared error loses 0.07 QWK. The oracle's 0.66 is not reachable.
49. **Polynomial features add nothing, and only alcohol moves between labels** (E71). Degree 1 on all 11 features is
    the Ridge baseline (0.4045); degree 2 adds no R^2 and costs 0.006 QWK, degree 3 overfits. Like the MLP, it predicts
    no class 8. Per label, only alcohol moves more than 0.25 SD, and on it classes 3 and 8 look like middle classes.

## 6. Next experiments / TODO

- [x] SHAP explanations (global, dependence, local) for `lgbm_reg` and `cat_reg` (E08, `src/explain_shap.py`).
- [x] EBM shape functions as an interpretable-by-design comparison with the SHAP plots (E10, `src/explain_ebm.py`).
- [x] Alcohol step indicators / `floor(alcohol)` for the CLM, EBM and ontram GAM (E11). Large gain for the CLM,
      none for EBM.
- [x] ontram hybrid: a shape network for alcohol with linear terms for the rest (E12).
- [x] Replace hierarchical branch classifiers with shared-score, group-specific thresholds (E23); no gain over
      global QWK thresholds.
- [x] Add a class-5/6 specialist after the global classifier (E24); small gain, no rare-class recovery.
- [x] Evaluate a binary class-5-vs-rest classifier and report class-wise predictions (E25).
- [x] Compare a single tuned decision-tree regressor with LightGBM and visualize the final tree (E26).
- [ ] A less restrictive intercept, e.g. cut points that depend on alcohol band only (non-proportional odds for
      alcohol). E09 found evidence against proportional odds; check whether it is all in alcohol.
- [x] Choose a glass-box final pick: the alcohol tree (`alcohol_tree.csv`, S5; E34) replaces the CLM + steps
      (`ens_single_clm_steps_alcohol.csv`), which scores lower and predicts no class 8.
- [ ] Select the two final submissions on Kaggle before 2026-12-22 15:55 UTC: `alcohol_tree.csv` (S5) and
      `ens_single_lgbm_reg.csv` (S3).
- [ ] Seed-bag `lgbm_reg` (3-5 seeds) to reduce variance.
- [ ] Repeat the CV with several seeds to tighten the +/-0.009 estimate before picking the final submissions.
- [ ] Possibly regularise EBM further (more smoothing, fewer interactions) and check whether it closes the gap.

## Entry template

```markdown
### E0X: <title> (YYYY-MM-DD)
- **Goal:**
- **Setup:** (script + parameters changed)
- **Results:** (nested CV unless marked OOF; public LB if submitted)
- **Takeaway:**
```
