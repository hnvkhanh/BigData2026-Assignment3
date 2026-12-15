# HW3 Experiment Log: Wine Quality (QWK)

Competition: `nycu-big-data-2026-fall-assignment-3`. It closes **2026-12-22 15:55 UTC** and is graded on QWK
and on explainability. The README covers how to run the code. This file records what was tried and what came
of it. Add new experiments at the bottom of section 4 and new rows to the submission log.

## 1. Status at a glance

| | |
|---|---|
| Best nested-CV QWK | 0.4215: LightGBM regression (`single:lgbm_reg`), tied with `single:lgbm_sp`. CatBoost scores 0.4200 (E08). |
| Best interpretable-by-design model | 0.4183: an 8-leaf depth-3 tree on alcohol only (E34), five rules. It ties `lgbm_reg` on the same folds (0.4178 in that protocol). The CLM + alcohol steps (`clm_steps`, E11-E12, 14 coefficients) scores 0.4168. In the 15-fold E38 protocol: isotonic on alcohol (cap 12.65) 0.4189, the tree 0.4172, `lgbm_reg` 0.4193 (E44). **With the fixed cut-point fitter (E52, `fit_thresholds_cd`): tree 0.4207, isotonic 0.4211, `lgbm_reg` 0.4206, a three-way tie; the CV tree now gives the 12-12.65 % band class 8 as S5 does (14 of 15 folds), and the same fitter on all of train reproduces S5 exactly.** |
| Tried since E38, no change to the picks | E39 class rebalancing on the alcohol-only models (weights, SMOTE: -0.002 to -0.05). E40 total SO2 / pH on top of alcohol (a line in SO2 adds nothing once alcohol is known). E41 CORAL, calibration and QWK-cost losses (within +/-0.001, or worse for median-like losses). E42 Confidence-Aware Learning (within +/-0.001). E43 LinearSVR on alcohol (= the OLS line, 0.4165). E44 HistGradientBoosting (alcohol 0.4165; all features 0.4197, = `lgbm_reg`) and LinearSVR on all features (0.4067-0.4126, above Ridge 0.4050 but below the trees). E45 IsolationForest gate with fallbacks (AUC 0.53 for errors; every fixed fallback loses). E46 VotingRegressor / VotingClassifier (best vote, isotonic + `lgbm_reg`, 0.4209 vs 0.4193, +0.0016 +/- 0.004 and picked from 15 votes, so noise; argmax and hard voting lose 0.05). E47 StackingRegressor of isotonic + `lgbm_reg` (learns about 49 / 51 weights; 0.4190-0.4200, below the 50/50 vote's 0.4209 and level with `lgbm_reg`). E48 IsolationForest per class on the chemistry without alcohol (AUC 0.506 for errors, chance; every fallback loses). E49 the reverse, a chemistry-only model gated by alcohol IsolationForests (the gate finds errors, AUC 0.56, but the hybrid is below the alcohol tree on 15/15 folds at every rate). E50 a chemistry-only LightGBM inside each confused alcohol zone of the tree (AUC 0.53-0.55 for the confused pair; the one gain, +0.003 at 12-12.65 %, is mostly kept by shuffled scores). E51 feature by feature and in pairs inside those zones (best CV AUC 0.52-0.55, at the shuffled-label chance level; the one consistent effect, lower pH for 7s than 6s, is about 0.2 SD). In QWK, single features in z56 / z10 / z67 are within +/-0.0014 of the tree; pH in the 12-12.65 % zone gains +0.0052 (13/15 folds; +0.0046, 20/2 on 25 fresh folds), about 0.003-0.004 beyond its shuffle control: but that was against fold trees that mostly give that band class 7; against S5's all-8 band the pH split gains -0.0004 (13/12 folds). Submitted as S8 (`alcohol_tree_ph.csv`): public LB 0.4441, -0.0018 vs S5. Every zone's best feature at once: +0.0019 vs the CV tree. No change to the picks. E52 fixed the CV protocol's cut-point fitter (see the interpretable-model row). E53 broke S5's QWK loss down: 22 % is 6 -> 5 under 10 % alcohol, the 11-12 % zone costs most per wine, classes 3/4/8 are 5 % of wines and 25 % of the cost; no feature separates them (only pH, pooled, at about 0.3 SD). |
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

Generated but not submitted: `ens_single_lgbm_sp.csv` (0.4215), `ens_hill.csv` (0.4208), `ens_tutz.csv`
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

### E01: single-model baselines (2026-11-30)
- **Goal:** check the pipeline end to end and get first numbers.
- **Setup:** `src/train.py`, 5-fold CV. LightGBM used `num_leaves=15, min_child_samples=40, lr=0.02, 600
  trees`, EBM used `interactions=10`, and the third model was RidgeCV on standardised features. Cut points
  were initialised at the label midpoints (the fitter was replaced afterwards).
- **Results** (OOF, optimistic):

  | model | naive rounding | tuned cut points |
  |---|---|---|
  | ridge | 0.279 | 0.406 |
  | LightGBM | 0.331 | 0.412 |
  | EBM | 0.324 | 0.415 |
- **Takeaway:** tuning the cut points adds 0.08-0.13 QWK, far more than the choice of model.

### E02: base learners from Buczak, Horn & Pauly (2025) (2026-11-30)
- **Goal:** implement the paper's ordinal methods and compare them with boosted models.
- **Setup:** `src/base_models.py`. Random forests use 500 trees, `min_samples_leaf=20, max_features=0.33`.
  LightGBM still used the E01 parameters. The CLM is a logit proportional-odds model on standardised
  features, with log1p applied to residual sugar, chlorides, both SO2 columns and sulphates.
- **Results** (nested CV):

  | model | QWK |
  |---|---|
  | naive_of (RF regression on scores 1..k) | 0.4202 +/- 0.007 |
  | rf_clf | 0.4189 +/- 0.009 |
  | rfsp (k-1 binary forests) | 0.4181 +/- 0.005 |
  | of_qwk (OSOA, see E03) | 0.4180 +/- 0.008 |
  | ebm | 0.4139 +/- 0.013 |
  | lgbm_sp | 0.4125 +/- 0.009 |
  | lgbm_reg | 0.4116 +/- 0.008 |
  | lgbm_clf | 0.4104 +/- 0.009 |
  | clm | 0.4040 +/- 0.010 |
- **Takeaway:** the heavily regularised forests beat the E01 LightGBM, and the CLM comes last. This matches
  the paper, where the CLM was not suitable for wine.

### E03: OSOA score optimisation with QWK as the objective (2026-11-30)
- **Goal:** test the paper's proposal (OSOA) with weighted kappa instead of Youden's J, which the paper
  lists as future work.
- **Setup:** Nelder-Mead over 5 inner class borders in (0, 1), starting from equal widths. Each evaluation
  fits a 150-tree RF on the scores Phi^-1(interval midpoints) and scores the out-of-bag QWK. 80 evaluations
  in total. The borders are chosen once on the full training set, then fixed for the 5-fold CV.
- **Result:** out-of-bag QWK rose from 0.3097 to 0.4144. Final borders were
  `[0.172, 0.345, 0.495, 0.566, 0.934]` and scores were `[-1.37, -0.65, -0.20, 0.08, 0.68, 1.84]`
  (`oof/of_qwk_borders.json`). The nested-CV score was **0.4180, below naive_of at 0.4202**.
- **Takeaway:** optimising the scores adds nothing once the cut points are tuned for QWK afterwards. The
  paper's finding that OF/OSOA rarely beat naive OF holds here too.

### E04: ensembles, first pass (2026-11-30)
- **Setup:** `src/ensemble.py` over all 9 E02 models.
- **Results** (nested CV): hill 0.4212, nnls 0.4200, avg 0.4188, tutz 0.4187, stack_lr 0.4168 and
  tutz_argmax 0.3648. The best single model was naive_of at 0.4202.
- **Takeaway:** the best ensemble gains only about 0.001 over the best single model, which is within noise.
  The paper's most-probable-class rule is far worse than expected class with tuned cut points.

### E05: regularisation sweep (2026-11-30)
- **Goal:** find out why the forests beat LightGBM. The guess was that LightGBM is under-regularised for
  labels this noisy.
- **Setup:** scratch sweep with the same 5 folds, scored on OOF (optimistic).
- **RF regression** (`min_samples_leaf` x `max_features`):

  | leaf | mf=0.33 | mf=0.6 |
  |---|---|---|
  | 10 | 0.4178 | 0.4146 |
  | 20 | 0.4233 | 0.4230 |
  | 40 | 0.4228 | **0.4236** |
  | 80 | 0.4185 | 0.4234 |
  | 150 | 0.4187 | 0.4229 |
- **LightGBM regression** (all with subsample 0.7, colsample 0.7, lambda 5):

  | leaves | min_child | trees | lr | QWK |
  |---|---|---|---|---|
  | 7 | 100 | 800 | 0.01 | **0.4228** |
  | 7 | 200 | 1500 | 0.005 | 0.4222 |
  | 4 | 200 | 1500 | 0.01 | 0.4220 |
  | 15 | 300 | 800 | 0.01 | 0.4212 |
  | 31 | 500 | 800 | 0.01 | 0.4180 |
  | (E01: 15 leaves, 40 min_child, lr 0.02) | | | | 0.4117 |
- **Takeaway:** shallow, heavily regularised LightGBM gains about 0.01. The RF setting
  (leaf 20, mf 0.33) was already close to its best, so it was left unchanged.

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

### E07: public leaderboard check (2026-11-30)
- **Results:** S1-S3 in section 3. The ordering nnls > lgbm_reg > ebm matches CV, within noise.
- **Takeaway:** public scores are about 0.02 above CV for every file, which probably comes from the public
  split. The 0.0037 gap between nnls and lgbm_reg is noise, so it is not a reason to change the plan. Do not
  tune against the public LB.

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
  slightly. Volatile acidity is close to irrelevant, unlike in the original UCI data.
- **Takeaway:** CatBoost matches LightGBM but does not beat it, and adds nothing to the ensembles. Its main
  value is a second, independent tree model that gives the same SHAP story, which makes the explanation
  more credible. Keep `lgbm_reg` as the primary submission.

### E09: ONTRAM (ordinal neural network transformation models) (2026-11-30)
- **Paper:** Kook, Herzog, Hothorn, Duerr & Sick (2022), "Deep and interpretable regression models for ordinal
  outcomes", *Pattern Recognition* 122, 108263. Their tabular test case is the original red-wine data.
- **Goal:** test the paper's interpretable-to-flexible family of ordinal neural networks on our data. The
  focus is the **ontram GAM**, which is interpretable by design, non-linear, and gives one log-odds-ratio
  curve per feature.
- **Setup:** `src/ontram.py` (PyTorch, CPU). P(Y <= k | x) = sigmoid(theta_k - shift(x)), trained on the
  ordinal NLL (paper eq. 8), with monotone cut points via theta_k = theta_1 + sum exp(gamma_i) (eq. 9).
  The five models from the paper's Table 2 are:

  | name | paper | transformation function |
  |---|---|---|
  | `ontram_si_ls` | SI-LS_x | theta_k - x'beta (proportional odds, same model as the CLM) |
  | `ontram_gam` | SI-CS*_x | theta_k - sum_j beta_j(x_j), one 1->16->16->1 network per feature |
  | `ontram_si_cs` | SI-CS_x | theta_k - beta(x), a 2x64 network |
  | `ontram_ci` | CI_x | theta_k(x), complex intercept from a 2x64 network |
  | `mcc` | MCC | 2x64 network, softmax cross-entropy |

  Inputs get log1p on the skewed features and are then standardised. Training uses AdamW with batch 512 and
  early stopping on a 10% split of the fitting rows (patience 25). Each model is a deep ensemble of 5
  networks with averaged probabilities, as in the paper. The 5-fold CV took 23-95 s per model.
- **Probabilistic scores** (OOF; `results/proba_scores.csv`; lower is better for NLL and RPS, which are the
  paper's metrics):

  | model | NLL | RPS | QWK (OOF, optimistic) |
  |---|---|---|---|
  | lgbm_clf | **1.0606** | **0.0726** | 0.4230 |
  | rf_clf | 1.0624 | 0.0729 | 0.4225 |
  | lgbm_sp | 1.0626 | 0.0726 | 0.4237 |
  | ontram_ci | 1.0687 | 0.0735 | 0.4033 |
  | rfsp | 1.0693 | 0.0730 | 0.4227 |
  | mcc | 1.0715 | 0.0736 | 0.4053 |
  | ontram_gam | 1.0826 | 0.0734 | 0.4141 |
  | ontram_si_cs | 1.0877 | 0.0739 | 0.4029 |
  | clm | 1.0892 | 0.0741 | 0.4071 |
  | ontram_si_ls | 1.0895 | 0.0741 | 0.4051 |
- **Nested-CV QWK** (`ensemble.py --tag with_ontram`, `results/ensemble_cv_with_ontram.csv`): ontram_gam
  **0.4121**, ontram_si_ls 0.4028, ontram_ci 0.4011, mcc 0.3997, ontram_si_cs 0.3974. For comparison, CLM
  scored 0.4040, EBM 0.4139 and lgbm_reg 0.4215. With 15 models, the best blends were stack_lr 0.4210, hill
  0.4204 and nnls 0.4200, so the ONTRAM models add nothing to the ensembles.
- **The paper's claims, checked on our data:**
  - *SI-LS matches the classical proportional odds model.* Confirmed: NLL 1.0895 vs 1.0892, and the
    coefficients agree to 2-3 decimals (`results/ontram_si_ls_coefs.csv`). Examples: alcohol 0.873 vs 0.873,
    total SO2 -0.157 vs -0.157.
  - *CI matches MCC.* Confirmed, and CI is slightly better: NLL 1.0687 vs 1.0715. CI also converges fast (best
    validation epoch about 7 in a trace).
  - *More flexibility gives better NLL.* Partly. The flexible intercept (CI) beats every model that keeps
    proportional odds by about 0.015-0.02 NLL. **The proportional-odds assumption looks violated:** the
    effect of x differs between class boundaries.
- **QWK vs NLL:** ontram_ci has the best NLL of the neural models but one of the worst QWKs. The paper
  discusses this: models fitted for proper scoring rules (NLL/RPS) and models judged on a classification
  metric (QWK) are answering different questions. For QWK, the additive GAM structure helps more than raw
  flexibility.
- **Interpretation (ontram GAM fitted on all of train, 5 networks):** `figures/ontram/gam_shapes.png`
  (the paper's Fig. 9 for this data) and `results/ontram_gam_effect_range.csv`. The y-axis is a log
  odds-ratio for a higher class, so it is directly interpretable.
  - **Alcohol** dominates (curve range 3.2 log-odds). It is flat below 10%, then jumps by about 1.0 at 10%
    (odds of a higher class about x2.7), then rises roughly linearly. The networks smooth the steps at 11%
    and 12% that the trees and SHAP showed (E08). This probably explains part of the GAM's QWK gap to the
    trees.
  - **Total SO2** has a negative effect (range 0.67), mostly between 10 and 50. **Free SO2** is negative below
    about 10 and flat above. **Fixed acidity** is mildly positive.
  - Volatile acidity, residual sugar, citric acid, chlorides and pH are flat (range under 0.2).
  - The SI-LS odds ratios per 1 SD tell the same story with one number each: alcohol x2.39, total SO2
    x0.86, free SO2 x1.12. Every other feature is within x0.97-1.07.
- **Takeaway:** ONTRAM does not compete with the trees on QWK. The best version (GAM, 0.4121) is about level
  with EBM, about 0.009 above the linear CLM, and about 0.009 below lgbm_reg. Its value is
  interpretability: odds ratios and log-odds-ratio curves are model parameters, not post-hoc estimates.
  The NLL comparison also gives evidence against proportional odds. The ontram GAM is a good interpretable
  model to present in the report next to `lgbm_reg` + SHAP. Its submission is
  `ens_single_ontram_gam_with_ontram.csv` (not submitted).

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

### E11: alcohol step features for the linear, EBM and GAM models (2026-12-14)
- **Goal:** E08 found that mean quality jumps at whole-number alcohol values. Give that structure to the models
  that cannot fit it from the raw value.
- **Check on the raw data:** mean quality just below / just above each threshold (0.2-wide windows):

  | threshold | 9.5 | **10** | 10.5 | **11** | 11.5 | **12** | 12.5 |
  |---|---|---|---|---|---|---|---|
  | jump in mean quality | +0.01 | **+0.38** | -0.03 | **+0.38** | -0.04 | **+0.33** | -0.04 |

  The half-integers are a control: nothing happens there. Above 13 % there are only 43 training wines, so no step
  was added there.
- **Setup:** two encodings (`common.py`):
  - *step indicators* `alcohol >= 10`, `>= 11`, `>= 12` (0/1, not standardised), added as linear terms. Each
    coefficient is the jump in log-odds at that level. Used by `clm_steps` (`base_models.py`) and by
    `ontram_gam_steps` / `ontram_hybrid_steps` (`ontram.py`, see E12).
  - *alcohol band* = floor(alcohol) as a 12th feature, for EBM (`ebm_band`), which then fits it as one step-shaped
    shape function.
- **Results** (nested CV, all on the same outer folds; `results/ensemble_cv_alcohol.csv`). The paired column is the
  per-fold difference to the model without the feature, which removes the fold-to-fold noise:

  | model | without | with | paired difference | folds improved | NLL without -> with |
  |---|---|---|---|---|---|
  | CLM | 0.4040 | **0.4168** | **+0.0129 +/- 0.0044** | 5/5 | 1.0892 -> 1.0779 |
  | ontram GAM | 0.4121 | 0.4142 | +0.0021 +/- 0.0034 | 3/5 | 1.0826 -> 1.0783 |
  | ontram hybrid (E12) | 0.4155 | 0.4165 | +0.0010 +/- 0.0009 | 4/5 | 1.0813 -> 1.0785 |
  | EBM (band) | 0.4139 | 0.4125 | -0.0015 +/- 0.0049 | 2/5 | (not probabilistic) |

- **Linear model:** the steps lift the CLM from last place among the interpretable models to first. With 3 extra
  parameters it closes 73% of its gap to LightGBM (0.0175 -> 0.0047). LightGBM is still ahead on all 5 folds,
  but by only 0.0047 +/- 0.0029.
- **GAM:** the ontram GAM networks smooth the steps (E09), and the step terms give a small, inconsistent gain in
  QWK but a clear gain in NLL (-0.004).
- **EBM:** no gain. EBM's fine binning already captures the steps (E10). With the band added, EBM splits the
  alcohol effect evenly between the two terms (0.142 each). The `alcohol band` term carries the steps
  (-0.13 / +0.03 / +0.25 / +0.43 quality points for the 9 / 10 / 11 / 12 % bands) and raw alcohol becomes a
  smooth ramp (`figures/ebm_band/shapes.png`). The total is the same as before (correlation with SHAP 0.993).
  Splitting one effect over two terms makes each term harder to read, so plain `ebm` is the better model to
  show.
- **Submission:** `ens_single_clm_steps_alcohol.csv` (not submitted). It predicts no class 8 (classes 5/6/7 =
  5361/2414/2225), whereas `lgbm_reg` predicts 303 eights. Its fitted cut points put the top wines into class 7.
- **Takeaway:** the step structure is real, and it matters most for the model that is most interpretable: a
  proportional-odds model with 14 coefficients is now within 0.005 QWK of the best tree model.

### E12: ONTRAM hybrid, a shape network for alcohol and linear terms for the rest (2026-12-14)
- **Goal:** the paper's interpretability / flexibility trade-off. E09-E10 suggest that alcohol is the only
  non-linear feature, so test a model that is non-linear only there.
- **Setup:** `src/ontram.py`, new `AdditiveShift` (shape networks for a chosen set of inputs, linear terms for the
  rest), same intercepts, training and 5-network deep ensembles as E09:

  | model | shift beta(x) |
  |---|---|
  | `ontram_hybrid` | beta_alc(alcohol) + x_rest'b (1 network, 10 linear terms) |
  | `ontram_hybrid_steps` | the same + the 3 step terms of E11 |
  | `ontram_gam_steps` | the ontram GAM (11 networks) + the 3 step terms |

  `--interpret alcohol` refits these and the CLMs on all of train. It writes `figures/ontram/alcohol_effect.png`
  (the alcohol effect of every model), `figures/ontram/hybrid_coefs.png` and `results/ontram_hybrid_coefs.csv`
  (linear terms), and `results/alcohol_curves.csv`.
- **Results** (nested CV, paired differences on the same outer folds; NLL from `ontram.py --report`):

  | model | QWK | NLL | vs ontram GAM | vs ontram SI-LS (linear) |
  |---|---|---|---|---|
  | ontram SI-LS (E09) | 0.4028 | 1.0895 | | |
  | ontram GAM (E09) | 0.4121 | 1.0826 | | |
  | **ontram hybrid** | **0.4155** | **1.0813** | +0.0034 +/- 0.0043 (4/5 folds) | **+0.0127 +/- 0.0058 (5/5)** |
  | ontram hybrid + steps | 0.4165 | 1.0785 | | |
  | ontram GAM + steps | 0.4142 | 1.0783 | | |
  | CLM + steps (E11) | 0.4168 | 1.0779 | | |

- **Only alcohol needs to be non-linear.** One network for alcohol plus 10 linear terms beats the GAM with 11
  networks in both QWK (within noise) and NLL. Its linear coefficients match the classical CLM's: all 10 hybrid
  estimates are inside the CLM's 95% CIs, with or without the step terms. The spread across the 5 networks is at
  most 0.016 (0.007 with the step terms).
- **The alcohol effect** (`figures/ontram/alcohol_effect.png`): without step terms, the networks catch the jump
  at 10% sharply. They smooth the one at 11% over several tenths of a percent and miss the one at 12% entirely,
  rising straight through it. The linear CLM forces a straight line, which is wrong almost everywhere. With step
  terms, all three models agree: average log-odds levels of about -0.74, +0.26, +1.41 and +2.14 in the 9, 10, 11
  and 12 % bands. Within each band the effect is nearly flat
  (range of 0.05 log-odds for the CLM, against 0.86 per band when alcohol is forced to be linear).
- **Final interpretable model (CLM + steps, `results/ontram_hybrid_coefs.csv`).** Log-odds ratios for a higher
  quality class, with 95% CIs:

  | term | log odds-ratio | odds ratio |
  |---|---|---|
  | alcohol >= 10 % | 1.06 [0.93, 1.19] | x2.9 |
  | alcohol >= 11 % | 1.22 [1.07, 1.37] | x3.4 |
  | alcohol >= 12 % | 0.81 [0.61, 1.01] | x2.2 |
  | alcohol within a band (per SD) | -0.06 [-0.16, 0.05] | none |
  | total sulfur dioxide (per SD of log) | -0.12 [-0.18, -0.07] | x0.88 |
  | free sulfur dioxide (per SD of log) | +0.10 [0.05, 0.16] | x1.11 |
  | fixed acidity (per SD) | +0.07 [0.03, 0.11] | x1.07 |
  | sulphates (per SD of log) | +0.05 [0.02, 0.08] | x1.05 |
  | chlorides (per SD of log) | +0.04 [0.01, 0.07] | x1.04 |
  | volatile acidity, citric acid, residual sugar, density, pH | CIs include 0 | |

  A wine at 12% alcohol has about 22 times the odds of a higher class than one at 9.x %, all else equal
  (exp(1.06 + 1.22 + 0.81)). Inside a band, more alcohol does nothing.
- **Note on the step terms of the network models:** in `ontram_hybrid_steps` and `ontram_gam_steps` the alcohol
  network takes over part of each jump, so their step coefficients are smaller (0.66 / 1.00 / 0.78 for the
  hybrid) and vary more across seeds (sd up to 0.19). Their total alcohol curve is the same as the CLM's. That
  is why the CLM, where the split is unique, is the one to report.
- **Submission (S6):** `ens_single_ontram_hybrid_steps_alcohol.csv`. **Public LB (2026-12-14): 0.4375**, below
  `lgbm_reg` (0.4409) and `ens_nnls` (0.4446) but within the +/-0.01-0.015 public LB noise of both.
- **Takeaway:** the paper's trade-off resolves cleanly on this data. Flexibility is only needed for alcohol, and
  once alcohol is given its step structure, even that can be a linear model. The CLM + steps is the simplest
  model in the study, is about as good as any interpretable model, and is 0.005 below LightGBM.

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

### E14: two-stage model, the other 10 features first, then alcohol (2026-12-14)
- **Goal:** make the non-alcohol features contribute more. Stage 1 compresses the 10 features without alcohol into
  one `other score`; stage 2 predicts quality from [alcohol, other score].
- **Setup:** `src/two_stage.py`. Stage 1 is run as an inner 5-fold CV inside each base fold, so stage 2 is trained on
  out-of-fold stage-1 scores (no leakage). Variants: `two_stage` (stage 1 predicts quality, stage 2 LightGBM),
  `two_stage_resid` (stage 1 predicts quality minus the wine's alcohol-band mean), `two_stage_linear` (stage 2 =
  linear regression on the 3 alcohol steps + other score), and `lgbm_additive` (one LightGBM with interaction
  constraints: a tree splits on alcohol or on the other 10, never both, so prediction = f(alcohol) + g(other 10),
  fitted jointly). Every variant is run with 6 LightGBM seeds (42, 0-4) and compared with `lgbm_reg` on the same
  seeds and nested-CV folds. "Other share" = mean |contribution of the 10 features together| / (that + mean
  |alcohol contribution|), from TreeSHAP or the linear terms. Results: `results/two_stage.csv`,
  `two_stage_summary.csv`, `figures/two_stage/`, and seed-42 predictions in `oof/two_stage*.npz`,
  `oof/lgbm_additive.npz`.
- **Results** (nested CV, mean over 6 seeds):

  | variant | QWK | vs lgbm_reg (paired) | other share | QWK lost, others shuffled |
  |---|---|---|---|---|
  | alcohol only | 0.4167 | -0.0030 | 0% | 0 |
  | two_stage | 0.4163 | -0.0034 (0/6 seeds better) | 10.1% | 0.0013 |
  | two_stage_resid | 0.4166 | -0.0031 (1/6) | 10.7% | 0.0009 |
  | two_stage_linear | 0.4165 | -0.0033 (0/6) | 6.6% | 0.0018 |
  | **lgbm_additive** | **0.4197 +/- 0.0003** | 0.0000 | 13.4% | 0.0028 |
  | lgbm_reg | 0.4197 +/- 0.0020 | | 14.7% | 0.0045 |

- **The two-stage models fall back to the alcohol-only score.** The other features end up contributing *less*
  than in `lgbm_reg`, not more.
- **Why:** without alcohol, stage 1 learns to predict alcohol from its proxies. Its score correlates 0.275 with
  alcohol (0.086 for the other-feature part of `lgbm_reg`), the alcohol band explains 10% of its variance (1.3%),
  and it is about twice as wide (SD 0.136 vs 0.063 quality points). Stage 2 already has alcohol, so it discounts
  the score: the linear stage 2 keeps 0.19 of it. Within each alcohol band, quality barely changes across the
  stage-1 deciles (`figures/two_stage/other_score_by_band.png`).
- **Removing the proxy does not help either.** With the residual target, the score no longer tracks alcohol
  (correlation 0.03), but the QWK stays at 0.4166. In one-off checks (not in the script), fitting alcohol first and
  then the other features on what is left, with no stage 2, scored 0.4143-0.4166 over 3 seeds. In a LightGBM with
  no interactions at all (one feature per tree), the score was 0.4170 over 6 seeds. The other features' +0.003
  shows up only when alcohol and the other features are fitted jointly, and needs interactions among the other
  features (but none with alcohol).
- **Takeaway:** forcing the other features to go first does not make them more useful. There is little in them to
  extract, and a sequential fit loses that little. `lgbm_additive` gives the separation the two-stage idea was after
  (an alcohol effect plus an other-feature effect, with no interaction between them) at the same QWK as `lgbm_reg`,
  and its score varies about 6x less across seeds. It is a good candidate for an explainable final model.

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

### E16: feature effects class by class (2026-12-14)
- **Goal:** 82% of the wines are quality 5 or 6, so pooled statistics mostly describe the 5-vs-6 difference.
  Look at each class, and at each boundary between adjacent classes, separately.
- **Setup:** `src/class_analysis.py` (about 10 s). Results: `results/class_*.csv`, `figures/classes/`.
  - Per-class mean z-scores.
  - For each adjacent pair (3|4 ... 7|8), on the wines of those two classes only:
    - the univariate AUC of every feature (Hanley-McNeil CIs);
    - a dedicated LightGBM classifier, 5-fold CV AUC, with all features, alcohol only, and without alcohol;
    - the AUC of the global `lgbm_reg` OOF score.
  - One-vs-rest classifiers for every class.
  - Mean signed TreeSHAP of `lgbm_reg` among the wines of each class.
- **Alcohol is not monotone in quality.** Mean alcohol z-score by class:

  | quality | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|
  | n | 87 | 459 | 6307 | 6059 | 1884 | 204 |
  | mean alcohol (%) | 10.33 | 10.17 | 9.81 | 10.26 | 11.14 | 10.80 |
  | alcohol z | +0.16 | -0.01 | -0.42 | +0.08 | +1.05 | +0.68 |

  - Class 5 has the least alcohol, not class 3.
  - Class 8 has less alcohol than class 7.
  - Class 4's alcohol distribution cannot be told apart from class 6 (KS p = 0.25) or from the pooled 5-7 wines
    (p = 0.27).
  - Class 3 differs from the pooled 5-7 wines only weakly (p = 0.035).
  - The rare classes look like ordinary wines, not like more extreme versions of their neighbours.
- **No other feature takes over at the edges.**
  - Besides alcohol, no feature reaches |z| > 0.23 in any class. The largest are total SO2 at -0.22 / -0.23 in
    classes 7 / 8 and citric acid at +0.20 in class 3 (n = 87, CI about +/-0.2).
  - Univariate AUCs of the other 10 features stay within 0.44-0.56 at every boundary. The significant ones are
    at 4|5, 5|6 and 6|7, and all are 0.52-0.55 or 0.44-0.48.
- **Boundary by boundary** (5-fold CV AUC):

  | boundary | pair model, all | alcohol only | without alcohol | global `lgbm_reg` score |
  |---|---|---|---|---|
  | 3\|4 | 0.47 | 0.52 | 0.47 | 0.45 |
  | 4\|5 | 0.63 | 0.62 | 0.56 | **0.35** |
  | 5\|6 | 0.67 | 0.65 | 0.58 | 0.67 |
  | 6\|7 | 0.77 | 0.75 | 0.58 | 0.76 |
  | 7\|8 | 0.60 | 0.56 | 0.55 | **0.38** |

  - 3 and 4 cannot be separated at all.
  - At 5|6 and 6|7, the global model already matches a model trained only for that boundary.
  - At 4|5 and 7|8, the global model ranks the *better* class lower (AUC < 0.5). A dedicated pair model reaches
    0.63 / 0.60 by using alcohol *reversed*: class 4 has more alcohol than 5, class 8 less than 7.
  - A single monotone score cannot point the right way at all five boundaries at once.
  - Pair-model SHAP: alcohol holds 64-67% at 5|6 and 6|7, but only 43% at 4|5, 29% at 7|8 and 17% at 3|4.
    At the edges, the importance spreads thinly over features that carry no stable signal.
- **One-vs-rest AUC** (can a class be recognised at all?): 3 → 0.46, 4 → 0.52, 5 → 0.72, 6 → 0.58, 7 → 0.82,
  8 → 0.67. Classes 3 and 4 are at chance level. Class 8 scores 0.67 only because it shares class 7's higher
  alcohol, so it gets confused with 7.
- **What `lgbm_reg` does per class** (`figures/classes/class_shap.png`):
  - Mean prediction by true class 3-8: 5.65, 5.62, 5.49, 5.69, 6.06, 5.94. This is non-monotone, like alcohol.
  - Alcohol moves the prediction by -0.15 (class 5) to +0.37 (class 7). The other 10 features together move it
    by at most 0.04 in any class.
  - The model is not ignoring the rare classes. Their features carry no information that would push their
    predictions out of the middle.
- **Takeaway:** splitting by class confirms that the problem is not hidden structure behind the 5-6 majority. At
  the edges of the scale, the labels are close to unpredictable from these features, and partly inverted.
  Explanation: whatever the generator of this synthetic data did, it kept the alcohol → quality link for 5/6/7,
  but not for the rare classes.

### E17: correcting the class imbalance (2026-12-14)
- **Setup:** `src/imbalance.py` (about 70 s). Results: `results/imbalance*.csv`, `figures/imbalance/tradeoff.png`.
  - Methods: class weights (sqrt-inverse and fully balanced); SMOTE to full balance (own implementation,
    training folds only); a class-balanced multiclass LightGBM; a Frank & Hall ordinal decomposition (one binary
    model per cut, P(y > k), with and without 50/50 reweighting); argmax decisions; and cut points fitted for
    balanced accuracy instead of QWK.
  - Protocol: same base folds and nested CV as E13, 3 LightGBM seeds.
- **Results** (mean of 3 seeds; QWK = mean over outer folds, other metrics pooled over the held-out rows):

  | variant | QWK | vs reg | balanced acc. | recall 3-4 | precision 3-4 | recall 8 | precision 8 |
  |---|---|---|---|---|---|---|---|
  | reg (`lgbm_reg`, baseline) | **0.4186** | | 0.279 | 0% | (4 predicted) | 4.4% | 4.7% |
  | clf (multiclass, expected class) | 0.4185 | -0.0001 | 0.274 | 0% | | 3.1% | 2.3% |
  | ordinal_fh (Frank & Hall) | 0.4165 | -0.0021 | 0.282 | 0% | | 0.2% | 1.3% |
  | reg, cuts for balanced accuracy | 0.4122 | -0.0064 | 0.282 | 0% | | 0% | |
  | reg_w_sqrt | 0.3966 | -0.022 | 0.274 | 0.1% | 0.9% | 2.8% | 4.3% |
  | ordinal_fh_balanced | 0.3864 | -0.032 | 0.270 | 0.1% | 1.2% | 0.3% | 1.8% |
  | clf_argmax | 0.3760 | -0.043 | 0.248 | 0% | | 0% | |
  | clf_balanced | 0.3654 | -0.053 | 0.266 | 0.1% | 1.2% | 0.3% | 0.9% |
  | reg_w_balanced | 0.3336 | -0.085 | 0.253 | 0.6% | 4.4% | 1.3% | 0.9% |
  | reg_smote | 0.3330 | -0.086 | 0.255 | 0.6% | 5.2% | 0.3% | 1.8% |
  | clf_balanced_argmax | 0.2433 | -0.175 | 0.280 | 15.1% | **3.7%** | 15.0% | **2.9%** |

  Base rates: 3.6% of the wines are quality 3-4, and 1.4% are quality 8.
- **Every rebalancing method lowers QWK**, on every seed, by 0.02 to 0.18.
  - None raises balanced accuracy above the baseline's 0.279 by more than 0.003.
  - Only the balanced classifier with argmax predicts the rare classes in any numbers. It labels 2,241 wines as
    3-4 to catch 83 of 546, a precision of 3.7% against a 3.6% base rate: it picks rare wines at random.
  - For class 8 its precision is 2.9% against a 1.4% base rate. That is about 2x chance, matching the
    one-vs-rest AUC of 0.67 from E16.
- **Why:** E16 shows that the rare classes are not separable from the middle classes.
  - Reweighting cannot create a separation that the features do not contain.
  - It only shrinks the effective sample size: a class-3 wine weighs about 72x a class-5 wine under balanced
    weights. The model then fits noise in 87 wines and pulls the 5/6/7 predictions toward the middle, which costs
    recall on 6 (31% → 17%).
  - SMOTE interpolates between rare wines that already look like average wines, so it adds more of the same.
- **The imbalance is already handled by the cut points.** `fit_thresholds` chooses where to cut the score so that
  QWK is maximised. It is the QWK-optimal answer to the imbalance: predicting 3, 4 or 8 almost never is correct
  when those predictions would be right at chance rate, because QWK punishes a wrong far-off prediction
  quadratically.
- **Takeaway:** keep the unweighted model with QWK-fitted cut points. For the report, the class imbalance is
  worth showing (E16 explains it), but it is not something to "fix". The rare labels are not recoverable from
  these 11 features.

### E18: ordinal loss functions: CORAL, distance-aware NLL, EMD (2026-12-14)
- **Question:** `lgbm_reg` is trained on squared error, with QWK only in the cut points. Would an ordinal loss do
  better?
- **Setup:** `src/ordinal_losses.py` (about 2 minutes). Results: `results/ordinal_losses*.csv`,
  `figures/ordinal_losses/comparison.png`.
  - Model: the same MLP for every loss (ontram.py's 2 x 64 network and preprocessing, including the alcohol step
    indicators). Only the loss changes. 10 seeds x 5 folds per loss, nested-CV cut points as everywhere else.
  - Losses:
    - MSE.
    - Cross-entropy (CE).
    - CORAL: rank-consistent cumulative binary tasks with a shared score.
    - Distance-aware NLL: cross-entropy against soft ordinal labels q_j ∝ exp(-(j - c)^2 / t) (SORD), t = 0.5
      and 1.
    - Squared EMD between the predicted and true CDFs.
    - EMD + 0.5 CE.
  - Each loss is scored two ways: with QWK-fitted cut points, and with its own decision (round, argmax, or the
    CORAL count).
- **Results** (nested-CV QWK):

  | loss | single network (10 seeds) | vs MSE | seeds > MSE | 10-seed ensemble | own decision, no cut points |
  |---|---|---|---|---|---|
  | MSE | 0.4110 | | | 0.4150 | 0.318 |
  | cross-entropy | 0.4133 | +0.0023 | 7/10 | 0.4145 | 0.368 |
  | CORAL | 0.4128 | +0.0017 | 8/10 | 0.4150 | 0.332 |
  | SORD, t = 0.5 | 0.4136 | +0.0026 | 9/10 | 0.4159 | 0.366 |
  | **SORD, t = 1** | **0.4145** | +0.0034 | 10/10 | 0.4174 | 0.361 |
  | **EMD** | **0.4144** | +0.0034 | 10/10 | **0.4181** | 0.368 |
  | EMD + 0.5 CE | 0.4140 | +0.0030 | 10/10 | 0.4179 | 0.370 |
  | *`lgbm_reg` (reference)* | *0.4197 (6 seeds)* | | | | |

- **Within the MLP, the distance-aware losses help.**
  - SORD (t = 1) and EMD beat MSE on all 10 seeds, by +0.003. In the 10-seed ensemble the gain is similar
    (+0.0024 / +0.0031), but on only 4 of 5 outer folds.
  - CORAL is no better than plain CE. Its rank consistency changes nothing once cut points are fitted.
- **None of them reaches LightGBM.** The best MLP ensemble (EMD, 0.4181) is still 0.0016 below `lgbm_reg`.
  The network's handicap is not the loss but the model: the trees fit the alcohol steps and the small
  interactions more easily.
- **In LightGBM, the loss makes no difference.** SORD (t = 1) as a custom multiclass objective scores
  0.4186 +/- 0.0003, against 0.4181 +/- 0.0008 for the same objective with one-hot targets (cross-entropy).
  `lgbm_reg` (squared error) scores 0.4186 on the same 3 seeds (E17).
- **The cut points matter more than any loss.** Without them, every loss loses 0.04-0.10 QWK. No loss predicts
  the rare classes on its own (0-0.3 extreme predictions out of 15,000).
  - Squared error already penalises distance quadratically, like QWK. Once QWK-fitted cut points sit on top, an
    ordinal loss has little left to add.
- **Takeaway:** keep `lgbm_reg`. For a neural model (e.g. a future ONTRAM-style network), use EMD or SORD
  (t = 1) instead of MSE or plain NLL. For the explainability write-up, the loss choice does not change which
  features matter.

### E19: alcohol routing with class-specific models (2026-12-14)
- **Goal:** test whether an alcohol-only first-stage model can route wines into broad groups, after which all
  features distinguish the classes within each group.
- **Setup:** `src/hierarchical.py` (about 20 seconds). The mutually exclusive groups are A = {3, 4, 6},
  B = {7, 8}, C = {5}. The top-level LightGBM classifier sees only alcohol. Group A first predicts class 3 vs
  {4, 6}, then predicts 4 vs 6; group B predicts 7 vs 8; group C predicts 5. All branch classifiers use the 11
  features, 600 trees and `min_child_samples=20` for the rare-class branches. Each stage is fitted inside the
  outer training fold. Five-fold stratified CV (outer seed 2026), 3 LightGBM seeds (42, 0, 1); the reference is a
  single 600-tree LightGBM classifier on all features with the ordinary argmax decision. Both models use direct
  class decisions, without QWK-tuned cut points.
- **Results** (QWK is the mean over the 5 held-out folds per seed; other metrics are pooled over held-out rows,
  then averaged over 3 seeds):

  | model | QWK (mean ± seed SD) | accuracy | balanced accuracy | macro F1 | recall 3 | recall 4 | recall 5 | recall 6 | recall 7 | recall 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Alcohol-routed hierarchy | 0.3692 ± 0.0007 | 0.5426 | 0.2446 | 0.2434 | 0.0% | 0.0% | 75.4% | 48.8% | 22.5% | 0.0% |
  | Single-stage LightGBM, all features | 0.3763 ± 0.0008 | 0.5398 | 0.2476 | 0.2461 | 0.0% | 0.0% | 74.9% | 47.6% | 26.1% | 0.0% |

- **The stages look better on accuracy than they are.** The alcohol router is 56.2% accurate (recall: A 48.8%,
  B 21.6%, C 75.4%). The class-3-vs-rest branch is 98.7% accurate but has zero recall and precision for class 3:
  it predicts the majority side every time. The 4-vs-6 branch is 93.0% accurate but never predicts 4; the 7-vs-8
  branch is 90.2% accurate but never predicts 8. The cascade therefore predicts none of 3, 4 or 8, just like the
  direct classifier.
- **Takeaway:** this hierarchy does not solve the rare-class problem. QWK and balanced accuracy are both slightly
  below the direct classifier, and the router adds another way to lose a correct class. The high branch accuracies
  are dominated by the common class in each binary task; recall and precision must be checked before interpreting
  them. Results are in `results/hierarchical*.csv`; the dashboard's Experiments tab shows end-to-end recall and
  per-stage diagnostics.
- **Caveat: the branches are degenerate, not just weak.** Every branch predicts its majority class for every wine
  (class-6 and class-7 branch recall are exactly 100%, identical on all 3 seeds). The binary branches are
  unweighted and use the default 0.5 probability cutoff, and class 3 is only 1.3% of its branch. So E19 (and E20,
  which reuses these branches) shows that unweighted branches at a 0.5 cutoff ignore the rare classes; it does not
  rule out a hierarchy with class-weighted branches or tuned branch thresholds.
- **Caveat on the ± values:** all 3 seeds reuse the same outer folds (seed 2026); only the LightGBM seed changes.
  The seed SD (about 0.0007) therefore understates the real uncertainty; the SD over folds is about 0.010. This
  applies equally to the seed SDs reported for E20, E21, E23 and E24.

### E20: route class 5 first, then separate A from B with total sulfur dioxide (2026-12-14)
- **Goal:** improve the E19 router by first separating group C, then using an additional feature to route the
  remaining wines to A or B.
- **Setup:** `src/hierarchical_sulfur.py` (about 18 seconds). Stage 1 uses alcohol alone to separate C = {5} from
  A ∪ B = {3, 4, 6, 7, 8}. Stage 2 uses alcohol and total sulfur dioxide to distinguish A = {3, 4, 6} from
  B = {7, 8}; only wines not routed to C reach this stage. The downstream class-specific models, 5-fold stratified
  CV (outer seed 2026), 3 LightGBM seeds (42, 0, 1), and all-feature single-stage classifier reference are the same
  as E19.
- **Results** (QWK is the mean over the 5 held-out folds per seed; other metrics are pooled over held-out rows,
  then averaged over 3 seeds):

  | model | QWK (mean ± seed SD) | accuracy | balanced accuracy | macro F1 | recall 3 | recall 4 | recall 5 | recall 6 | recall 7 | recall 8 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Alcohol + total SO₂ hierarchy | 0.3641 ± 0.0006 | 0.5419 | 0.2418 | 0.2402 | 0.0% | 0.0% | 75.4% | 49.3% | 20.3% | 0.0% |
  | Single-stage LightGBM, all features | 0.3763 ± 0.0008 | 0.5398 | 0.2476 | 0.2461 | 0.0% | 0.0% | 74.9% | 47.6% | 26.1% | 0.0% |

- **The second router mostly chooses A.** Stage 1 identifies C with 75.4% recall and 58.7% precision. On true A/B
  wines, stage 2 is 77.6% accurate, but its recall is 95.9% for A and only 19.5% for B. The cascade still predicts
  none of classes 3, 4 or 8.
- **Takeaway:** adding total sulfur dioxide to the A/B router does not help. QWK falls from E19's 0.3692 to 0.3641,
  and group-B recall is lower (19.5% vs 21.6%). The extra feature does not resolve the overlap enough to offset
  the cascade's routing errors. Results are in `results/hierarchical_sulfur*.csv`; the Experiments tab shows its
  end-to-end recall and stage diagnostics.

### E21: focused alcohol interaction tests (2026-12-14)
- **Goal:** check whether the two strongest E15 interaction pairs, alcohol x pH and alcohol x citric acid, improve
  prediction when tested individually rather than allowing every alcohol interaction.
- **Setup:** `src/alcohol_interactions.py`. For each pair, compare an additive LightGBM with the pair allowed and
  with a shuffled-pair control. The original features remain available as singleton groups in all variants; the
  shuffled control permutes only the partner's pair-copy, preserving its original main effect and the added column
  count. Use 6 LightGBM seeds and strictly nested 5-fold CV: thresholds are fitted on inner out-of-fold predictions
  within each outer training fold, then evaluated on its held-out fold. Results: `results/alcohol_interactions*.csv`.
- **Results** (QWK is the mean over outer folds and seeds; deltas are paired across the six seed means):

  | pair | additive | pair allowed | shuffled control | pair - additive | pair - control |
  |---|---:|---:|---:|---:|---:|
  | alcohol x pH | 0.41934 | 0.41878 | 0.41831 | -0.00056 +/- 0.00166 | +0.00047 +/- 0.00096 |
  | alcohol x citric acid | 0.41875 | 0.41857 | 0.41793 | -0.00018 +/- 0.00097 | +0.00064 +/- 0.00166 |

- **Takeaway:** neither interaction improves QWK over its matched additive baseline. The pair-allowed model beats
  the shuffled control in 4/6 seeds for each pair (15/30 and 19/30 outer-fold comparisons, respectively), but it
  still loses to the additive model in 5/6 seeds for pH and 4/6 for citric acid. The small, inconsistent
  pair-versus-control differences do not establish a useful predictive interaction; retain the additive model.
  SHAP interaction rank alone did not translate into a generalizable QWK gain.
- **Built-in noise check:** the two additive baselines are almost the same model (they differ only in which
  duplicate partner column is present, both unconstrained singletons), yet they score 0.41934 and 0.41875, a gap of
  0.0006. That is as large as every interaction effect in the table, so those effects are within run-to-run noise.

### E22: original UCI red wine vs competition data (2026-12-14)
- **Goal:** check how closely the competition's synthetic data preserves the source dataset's feature and target
  distributions.
- **Setup:** downloaded the official UCI archive to `data/uci-wine-quality.zip` and extracted
  `data/uci_original/winequality-red.csv`. `src/compare_original_data.py` compares quality counts, missing and
  duplicate rows, exact feature-vector overlap, feature distributions, Spearman feature-quality correlations,
  and Pearson feature-feature correlations. It writes `results/original_vs_competition_*.csv`. The UCI data is
  not mixed into model training.
- **Dataset sizes and exact-row overlap:**

  | dataset | rows | duplicate feature rows | unique feature vectors shared with UCI |
  |---|---:|---:|---:|
  | UCI red | 1,599 | 240 | 1,359 |
  | Competition train | 15,000 | 0 | 0 |
  | Competition test | 10,000 | 0 | 0 |

  There are no missing feature values. The UCI duplicates are repeated full rows with the same quality label.
- **The quality balance is remarkably close:**

  | quality | UCI count (share) | competition train count (share) |
  |---:|---:|---:|
  | 3 | 10 (0.63%) | 87 (0.58%) |
  | 4 | 53 (3.31%) | 459 (3.06%) |
  | 5 | 681 (42.59%) | 6,307 (42.05%) |
  | 6 | 638 (39.90%) | 6,059 (40.39%) |
  | 7 | 199 (12.45%) | 1,884 (12.56%) |
  | 8 | 18 (1.13%) | 204 (1.36%) |

- **The inputs are not simple copies of the UCI rows.** No exact 11-feature vectors overlap. Feature means are
  generally within 0.28 UCI standard deviations, but the competition feature spreads are narrower: its standard
  deviation is only 0.30x the UCI value for chlorides, 0.38x for residual sugar, 0.64x for sulphates, and 0.73x
  for total sulfur dioxide. Part of this comes from the UCI tails (outlying chlorides and residual sugar values):
  on the interquartile range, which ignores the tails, the ratios are 0.55x for chlorides, 0.71x for residual sugar,
  0.61x for sulphates and 0.70x for total sulfur dioxide. The competition data is still narrower on every feature
  except citric acid (IQR ratio 1.00), but less extremely than the SDs suggest. The biggest distribution shifts
  are in total sulfur dioxide, residual sugar, sulphates, free sulfur dioxide and chlorides. Competition train and
  test feature distributions, by contrast, are very similar (largest univariate KS statistic 0.017).
- **Feature-quality relationships are substantially changed.** Spearman correlations (UCI -> competition train):
  volatile acidity -0.381 -> -0.002; sulphates 0.377 -> 0.061; citric acid 0.213 -> 0.013; alcohol 0.479 -> 0.391.
  Important feature-feature relationships also weaken: fixed acidity-density Pearson r is 0.668 -> 0.232, and
  density-alcohol is -0.496 -> -0.090.
- **Takeaway:** the synthetic competition preserves the overall class proportions and alcohol's leading role, but
  it changes feature variance and dependencies enough that conclusions from the UCI sample do not directly carry
  over. The competition's volatile-acidity signal, for example, is effectively absent. Treat the two datasets as
  different domains; these descriptive comparisons do not establish how the competition generator produced them.

### E23: shared score with router-specific thresholds (2026-12-14)
- **Goal:** remove E19/E20's branch classifiers and test whether a single continuous quality score plus group-specific
  cut points can retain the simpler ordinal-model approach.
- **Setup:** `src/hierarchical_thresholds.py`. Every method uses the same all-feature 800-tree LightGBM regressor.
  Compare global QWK thresholds with the E19 alcohol-only router and the E20 alcohol / total-SO2 router followed by
  group-specific thresholds. There are no class-specific branch models. Router groups remain A = {3, 4, 6},
  B = {7, 8}, C = {5}; routed outputs are thresholded into the classes allowed for that group, with C mapped to 5.
  For each outer fold, the global or group-specific thresholds are tuned against full-label QWK using inner out-of-fold
  score and router predictions, then evaluated on the held-out fold. Five outer folds (seed 2026), 5 inner folds,
  6 LightGBM seeds. Results: `results/hierarchical_thresholds*.csv`.
- **Results** (QWK is the mean over outer folds; deltas are paired against global thresholds across six seeds):

  | decision rule | QWK (mean +/- seed SD) | change vs global | seeds / folds improved | balanced accuracy | recall 7 | recall 8 |
  |---|---:|---:|---:|---:|---:|---:|
  | Global thresholds | 0.41935 +/- 0.00094 | — | — | 0.2731 | 52.7% | 5.1% |
  | E19 router + group thresholds | 0.37517 +/- 0.00258 | -0.04418 +/- 0.00223 | 0/6, 0/30 | 0.2368 | 14.1% | 3.8% |
  | E20 router + group thresholds | 0.36916 +/- 0.00183 | -0.05018 +/- 0.00126 | 0/6, 0/30 | 0.2362 | 13.7% | 3.3% |

  Both routed methods also have zero recall for classes 3 and 4. Their higher raw accuracy (about 0.532-0.534 vs
  0.508 for global thresholds) is misleading: balanced accuracy and QWK are lower. The E19 router recalls B only
  21.7%; E20 recalls B only 19.5%.
- **Takeaway:** replacing branch classifiers with thresholds does not fix the main problem. The hard router still
  sends wines to the wrong allowed-class set, and the group constraints suppress classes 7/8 rather than recovering
  them. Global thresholds win on all 6 seeds and all 30 outer-fold comparisons. Keep the global score + thresholds.
  E23's global baseline uses strictly inner-OOF threshold tuning, so compare the methods within E23 rather than
  directly against earlier scores from a different threshold-fitting protocol.

### E24: class-5/6 specialist after a six-class classifier (2026-12-14)
- **Goal:** test whether a model focused only on the common 5-vs-6 boundary can correct the global classifier.
- **Setup:** `src/specialist_56.py`. In each held-out fold, train a six-class LightGBM classifier on all training
  rows, then train a second LightGBM classifier only on training rows whose quality is 5 or 6. At prediction time,
  use the specialist only where the global model predicted 5 or 6; leave all other global predictions unchanged.
  The specialist uses its default binary decision threshold. Compare against the same global classifier on the
  same five folds (outer seed 2026), over 6 LightGBM seeds. Results: `results/specialist_56*.csv`.
- **Results** (QWK is the mean over five folds per seed; changes are paired across the six seeds):

  | method | QWK (mean +/- seed SD) | change vs global | seeds / folds improved | accuracy | balanced accuracy |
  |---|---:|---:|---:|---:|---:|
  | Global six-class classifier | 0.37604 +/- 0.00057 | — | — | 0.54010 | 0.24782 |
  | 5/6 specialist override | 0.37736 +/- 0.00041 | +0.00132 +/- 0.00046 | 6/6, 24/30 | 0.54102 | 0.24818 |

- **The gate sends most wines to the specialist.** It routes 93.1% of held-out wines; 85.1% of those are truly
  class 5 or 6, and it captures 96.1% of the true 5/6 wines. On routed true 5/6 examples, specialist accuracy is
  64.14%, versus 64.03% for the global model. End-to-end recall changes only slightly: class 5 rises from 74.9%
  to 75.2%, class 6 moves from 47.6% to 47.5%; classes 3, 4 and 8 remain at zero recall.
- **Takeaway:** the direction is consistent (6/6 seeds and 24/30 folds), but the +0.00132 QWK gain is small,
  balanced accuracy barely changes, and the specialist is only marginally more accurate on the routed true 5/6
  wines. It does not address the rare-class failures; treat this as a modest signal, not a meaningful overall fix.
  The specialist changes only 0.63% of the predictions it receives, which is why the effect is so small. The six
  seeds share the same five folds, so "6/6 seeds" is not six independent replications; the 24/30 fold count is the
  more informative consistency measure.

### E25: class 5 versus all other classes (2026-12-14)
- **Goal:** measure how well a binary model can identify quality 5 when every other quality is treated as
  “not 5.”
- **Setup:** `src/class5_vs_rest.py`. LightGBM uses all 11 features and the E16 one-vs-rest settings
  (400 trees, five-fold stratified OOF predictions, seed 42). A fixed 0.5 probability threshold predicts class 5.
  The table reports, for each true quality, the share predicted as 5 versus not 5.
- **Results:** ROC AUC 0.715; binary accuracy 67.4%; class-5 precision 59.0%, recall 73.7%, F1 0.656.

  | actual quality | predicted not 5 | predicted 5 |
  |---:|---:|---:|
  | 3 | 57.5% | 42.5% |
  | 4 | 50.8% | 49.2% |
  | 5 | 26.3% | 73.7% |
  | 6 | 55.2% | 44.8% |
  | 7 | 88.9% | 11.1% |
  | 8 | 78.9% | 21.1% |

- **Takeaway:** the classifier finds roughly three quarters of class-5 wines, but nearly half of class 6 and
  class 4 are also labeled 5. This is a binary detection experiment, not a six-class predictor; the fixed
  threshold was not tuned.

### E26: a single decision-tree regressor (2026-12-14)
- **Goal:** replace the boosted LightGBM ensemble with one interpretable tree while retaining regression scores
  and QWK-optimized class thresholds.
- **Setup:** `src/single_tree_regressor.py`. Nested five-fold CV (outer seed 2026); each outer training set selects
  tree depth (2-6) and minimum leaf size (50, 100, 200) using four-fold inner OOF scores and fitted QWK
  thresholds. The LightGBM regressor uses the same outer/inner splits and threshold procedure as a paired baseline.
  The final visualization is a full-data tree selected by five-fold OOF tuning.
- **Results:** the single tree scored **0.4057 +/- 0.0231** mean outer-fold QWK, versus **0.4178 +/- 0.0079**
  for LightGBM on the same folds; the tree won 1/5 folds. Its pooled OOF accuracy was 52.4% (LightGBM: 51.5%),
  but QWK favors respecting the ordinal distances. The selected full-data tree has depth 3 and 8 leaves.
  Its class-wise confusion percentages and fitted thresholds are saved under `results/single_tree_regressor_*.csv`;
  the plotted tree is `figures/single_tree_regressor.png`.
- **Public LB (S4, 2026-12-14):** `single_tree.csv` scored **0.4414**, level with `lgbm_reg` (0.4409) and below
  `ens_nnls` (0.4446). The public LB noise is about +/-0.01-0.015, so this does not overturn the paired CV gap
  of -0.012; it does show that the 8-leaf tree is not obviously worse on unseen data.
- **Takeaway:** a compact single tree is easier to inspect but gives up about **0.012 QWK** on average. Its larger
  fold SD comes almost entirely from one fold: on fold 2 it scores 0.361 vs LightGBM's 0.409. On the other four
  folds it is within 0.008 of LightGBM and wins fold 5, so with 5 folds and one LightGBM seed the evidence for
  general instability is weak. It still predicts class 6 as 5 for 46.4% of true class-6 wines.
- **The tree never predicts classes 3 or 4.** Its 8 leaf means run from 5.37 to 6.58, all above the fitted 4|5
  cut point (5.29), so the final tree and `single_tree.csv` contain no 3s or 4s. In the nested-CV predictions it
  gets 0 of 87 class-3 wines right and 3 of 459 class-4 wines (those came from fold trees with slightly different
  leaves), while calling 23 other wines class 4:

  | true class | wines | pred 3 | pred 4 | pred 5 | pred 6 | pred 7 | pred 8 |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 3 | 87 | 0 | 0 | 36 | 36 | 15 | 0 |
  | 4 | 459 | 0 | 3 | 231 | 160 | 64 | 1 |

- **A bigger tree does not fix it.** Ad-hoc check (not in the script): refit the tree with larger depth and smaller
  leaves, 5-fold OOF (seed 42), cut points fitted on the same OOF scores (optimistic, for comparing rows only):

  | max depth / min leaf | leaves | lowest leaf mean | QWK (OOF) | recall 3 | recall 4 |
  |---|---:|---:|---:|---:|---:|
  | **3 / 100 (selected)** | 8 | 5.37 | **0.423** | 0% | 0% |
  | 6 / 50 | 39 | 5.20 | 0.413 | 0% | 0% |
  | 8 / 20 | 105 | 4.95 | 0.388 | 0% | 0% |
  | 10 / 10 | 239 | 4.60 | 0.362 | 0% | 0.2% |
  | unlimited / 5 | 2,300 | 3.83 | 0.210 | 0% | 1.3% |

  Only when the tree shrinks to leaves of about 5 wines does any leaf mean fall toward 4, and by then it is
  memorising noise: it recovers 1.3% of class 4, none of class 3, and QWK halves. The depth-3 / 100-wine limit is
  not the cause. Wines rated 3 or 4 sit among 5s and 6s in every feature range (consistent with E16's one-vs-rest
  AUC of 0.46 / 0.52), so any leaf containing them averages 5 or higher. The cut-point fit agrees: it squeezes
  class 4 into a band only 0.01 wide (5.28-5.29), meaning QWK is higher with no 3/4 predictions than with some.
- **Explainability angle:** the tree shows the limit directly. The lowest-quality region the data supports is
  alcohol <= 9.97% with sulphates <= 0.73 (7,070 wines, mean quality 5.37), and even that region is mostly class 5.
  The same 0% recall for classes 3 and 4 holds for every QWK-competitive model (E17), so this is a property of the
  data, not of the single tree.

### E27: Keras MLP explained with FACE (2026-12-14)
- **Goal:** try FACE (Feature Attribution Computed Exactly; Carles-Bou & Carmona, *Neural Networks* 195, 108277,
  2026; https://github.com/CarlesBou/mlpxai), a local post-hoc explainer for ReLU feed-forward networks. A ReLU
  network is exactly linear around any input, so FACE writes each prediction as an intercept plus one contribution
  per feature, and the parts sum to the network output exactly (SHAP and LIME only approximate this).
- **Setup:** `src/mlp_face.py`. The FACE code is vendored unchanged in `src/vendor/mlpxai/` (CC0). It imports Keras 2
  internals, so the script runs in a separate TensorFlow 2.10 / Python 3.10 environment (the `uv run` command is in
  its docstring; about 3 minutes on CPU). Two networks, both MSE regression on standardised inputs, Nadam, early
  stopping on 10% of the fitting rows:
  - `repo`: the repository's regression architecture, 11 -> 30 -> 20 -> 5 -> 1 (ReLU).
  - `wide`: 2 x 64 ReLU with dropout 0.1, plus the alcohol step indicators (>= 10, 11, 12) as inputs, like E18.

  Base folds `common.folds` (seed 42), 3 seeds per fold averaged; scored like the leaderboard (cut points fitted on
  4/5 of the OOF scores, outer seed 2026), paired with `lgbm_reg` on the same folds. A fit whose predictions have
  SD < 0.05 is treated as a dead network and refitted with another seed. FACE explains the better variant, fitted
  on all of train, on 3,000 training wines; the step indicators' contributions are added to alcohol's.
- **Results** (nested CV):

  | network | QWK | vs `lgbm_reg` | folds better | dead fits refitted |
  |---|---:|---:|---:|---:|
  | `repo` (30-20-5), mean of 3 seeds | 0.3842 | -0.0373 +/- 0.0102 | 0/5 | 5 of 15 |
  | `wide` (64-64 + steps), mean of 3 seeds | **0.4146** | -0.0070 +/- 0.0056 | 1/5 | 0 of 15 |
  | `lgbm_reg` (reference) | 0.4215 | — | — | — |

  - The repository's architecture is fragile here: its 5-unit ReLU layer dies easily (in a first run without the
    refit check one seed output a near-constant score in all 5 folds, QWK -0.005), and even healthy fits reach only
    0.37-0.38. The `wide` network matches the E18 MLP (0.4145 single seed) and the ONTRAM models.
  - Like every model, it never predicts classes 3-4 correctly and predicts 46% of class 6 as 5
    (`results/mlp_face_confusion_counts.csv`).
- **What FACE shows** (`results/mlp_face_*.csv`, `figures/mlp_face/`):
  - **Exact:** intercept + contributions equals the network output to within 1e-6 on all 3,000 wines.
  - **The network learned the alcohol staircase.** Alcohol's contribution is flat within each band and jumps at
    10, 11 and 12%: about 0 -> +0.35 -> +0.85 -> +1.3 quality points (`figures/mlp_face/alcohol_contribution.png`),
    the same steps as E08/E11, the E26 tree and the EBM shapes.
  - **Global importance agrees with SHAP only on alcohol:** 59% of the total |attribution| (TreeSHAP on `lgbm_reg`:
    67%). The other features get 2-6% each and their order differs from SHAP's, as in E15.
  - **Local explanations show the class-6 problem exactly.** The most typical wines predicted 5, 6 and 7 are all
    true class 6. Alcohol contributes +0.04 / +0.38 / +0.90 (9.8 / 10.3 / 11.0% alcohol); the other ten features
    together move each prediction by at most 0.03. A class-6 wine below 10% alcohol is predicted 5 because of its
    alcohol, nothing else (`figures/mlp_face/local_examples.png`).
- **Caveats:** contributions are relative to the training mean of every feature (not a real wine), so a feature near
  its mean gets about 0 even if the network uses it. The decomposition is exact but local: a larger change in a
  feature can switch ReLU units and change the linear model, and the intercept differs per wine (5.27-5.33 here).
- **Takeaway:** FACE gives exact, per-wine explanations, but of a network that is 0.007 QWK below LightGBM; TreeSHAP
  gives approximate explanations of the best model. Both tell the same story: quality is decided by the alcohol
  band, and the other features barely move a prediction.

### E28: the E27 MLP without alcohol (2026-12-14)
- **Goal:** how much a neural network can learn from the other ten features, and whether it rebuilds alcohol from
  them. E13 asked the same question of LightGBM (0.1506 without alcohol).
- **Setup:** `src/mlp_no_alcohol.py`, in the E27 TensorFlow 2.10 environment. It uses the E27 `wide` network
  (2 x 64 ReLU, dropout 0.1, MSE) on the 10 non-alcohol features, with no step inputs. Protocol as in E27: base
  folds seed 42, 3 seeds averaged, nested-CV QWK (outer seed 2026), dead fits refitted (none were needed). FACE runs
  on a network fitted to all of train, over 3,000 training wines.
- **Results** (nested CV, same outer folds):

  | model | QWK | SD over folds | Spearman with quality | Spearman with alcohol |
  |---|---:|---:|---:|---:|
  | MLP without alcohol, mean of 3 seeds | 0.1211 | 0.0109 | 0.138 | 0.241 |
  | single seeds | 0.1186 / 0.1254 / 0.1110 | | | |
  | LightGBM without alcohol (E13) | 0.1506 | 0.0125 | | |
  | MLP with alcohol (E27 wide) | 0.4146 | 0.0101 | | |
  | `lgbm_reg`, all 11 features | 0.4215 | 0.0092 | 0.406 | 0.836 |

  - Removing alcohol costs the MLP 0.29 QWK (LightGBM: 0.27). The ten other features carry a weak signal, and
    LightGBM extracts a bit more of it than the network.
  - The predictions are close to unordered. Class 5 is predicted 6 more often than 5 (2,764 vs 2,074), and only 335
    of 1,918 class-7 wines are predicted 7 (`results/mlp_no_alcohol_confusion_counts.csv`).
  - The network never sees alcohol, but its score still has a rank correlation of 0.24 with alcohol. Part of what it
    learns is a proxy for alcohol, built from features that correlate with it.
- **What FACE shows** (`results/mlp_no_alcohol_importance.csv`, `figures/mlp_face/no_alcohol_importance.png`;
  fidelity error 9.5e-7):
  - Total sulfur dioxide takes 26% of the attribution and free sulfur dioxide 16%, then fixed acidity 10%, density
    8%, and citric acid and sulphates 8% each.
  - Total sulfur dioxide's mean |contribution| is 0.114, 3.4 times its value in the E27 network that sees alcohol
    (0.033). It is the feature most correlated with alcohol (Spearman -0.16) and has the strongest correlation with
    quality of the ten (-0.09). The network leans on it as the best substitute for alcohol, but it is a weak one.
- **Caveats:** the averaged model scoring below seed 2 alone (0.1211 vs 0.1254) is within the fold SD of about 0.01.
  `oof/mlp_no_alcohol.npz` is picked up by `ensemble.py` like any other OOF file; it adds nothing to an ensemble.
- **Takeaway:** quality in this data is decided mainly by the alcohol band. Without alcohol, the network tries to
  rebuild it from sulfur dioxide, and the score falls to 0.12.

### E29: making the MLP use the other ten features alongside alcohol (2026-12-14)
- **Goal:** the E27 MLP puts 59% of its FACE attribution on alcohol. Can constraints push weight onto the other ten
  features without losing QWK?
- **Setup:** `src/mlp_alcohol_constraints.py` (E27 TF 2.10 environment). Four changes to the E27 `wide` network, with
  strengths fixed before any result was seen:
  - `alcohol_dropout`: alcohol and its 3 step inputs are set to their mean for a random 50% of each batch.
  - `attribution_penalty`: loss = MSE + 0.5 x the share of |gradient x input| that falls on alcohol (an
    attribution prior).
  - `residual`: a small MLP f(alcohol + steps), then the 64-64 MLP g on the other ten fitted to y - f.
  - `capped_branch`: two additive branches trained jointly, with the alcohol branch clipped to +/-0.5 quality
    points.

  The protocol is as in E27: base folds seed 42, 3 seeds averaged, nested-CV QWK with outer seed 2026, paired with
  E27 and `lgbm_reg`. Attributions are gradient x input on 3,000 training wines; for a plain ReLU stack this is
  exactly FACE, which the script checks.
- **Results** (`results/mlp_alcohol_constraints_{summary,importance}.csv`):

  | variant (mean of 3 seeds) | QWK | vs E27 | vs `lgbm_reg` | alcohol share of attribution |
  |---|---:|---:|---:|---:|
  | E27 wide MLP (baseline) | 0.4146 | | -0.0070 | 59% |
  | `alcohol_dropout` | 0.4130 | -0.0016 | -0.0085 | 50% |
  | `residual` | 0.4131 | -0.0015 | -0.0084 | (see caveat) |
  | `capped_branch` | 0.4021 | -0.0125 | -0.0195 | 9% |
  | `attribution_penalty` | 0.3608 | -0.0538 | -0.0607 | 22% |

  - Whatever moves attribution off alcohol costs QWK. The penalty and the cap cut alcohol's share to 22% and 9%,
    and lose 0.05 and 0.01. The weight goes mostly to total and free SO2, the best alcohol proxies (E28).
  - `capped_branch` is unstable across seeds: 0.340, 0.360 and 0.413.
  - The two changes that keep QWK (dropout, residual) are within noise of E27, and no variant separates class 6
    from class 5 below 10% alcohol better (AUC 0.50-0.52, as before).
- **Caveat:** for `residual`, gradient x input is not measured from the mean, because f is fitted on raw quality
  and has a large bias. Alcohol's 3.43 (92%) is that offset, not an effect size; E30 explains this design properly.
- **Takeaway:** the network does not neglect the other features: they carry little signal. Forcing it to use them
  trades accuracy for proxies of alcohol.

### E30: alcohol baseline + lambda x chemistry correction (2026-12-14)
- **Goal:** the E29 `residual` model is f(alcohol) + g(other ten). Does a shrunken correction, f + lambda x g, do
  better than the full one?
- **Setup:** `src/mlp_residual_lambda.py` (E27 environment). f and g are as in E29 `residual`. Their OOF scores are
  kept apart, so every lambda in 0, 0.1, ..., 1.5 is scored on the same networks. Lambda and the cut points are
  chosen on 4/5 of the OOF rows in each outer fold (seed 2026) and scored on the other 1/5.
- **Results** (`results/mlp_residual_lambda_{summary,curve,folds}.csv`, `figures/mlp_face/residual_lambda.png`):

  | model | QWK | vs `lgbm_reg` |
  |---|---:|---:|
  | f + lambda x g, lambda nested (chosen: 0.2, 0.8, 0.7, 0.7, 0.7) | **0.4193** | -0.0022 +/- 0.0019 (better on 1/5) |
  | alcohol baseline only (lambda = 0) | 0.4170 | -0.0045 |
  | full correction (lambda = 1, E29 `residual`) | 0.4131 | -0.0084 |
  | `lgbm_reg` | 0.4215 | |

  - The curve is flat from 0 to 0.9 (0.4170-0.4196) and drops by about 0.005 at lambda >= 1. The full correction
    overfits, while a shrunken one adds at most +0.002 over alcohol alone, which is within noise.
  - Lambda on all OOF rows is 0.8. With it, the correction moves a prediction by 0.043 on average (95th
    percentile 0.109; baseline SD 0.347) and changes the class of 0.96% of wines: 53 become right, 33 become
    wrong.
  - Every prediction splits exactly into baseline + correction. Example: a class-6 wine at 9.5% alcohol gets
    baseline 5.39 (class 5) and correction +0.37, giving 5.76 (class 6). It is the wine with the largest positive
    correction below 10% alcohol.
- **Takeaway:** a damped chemistry correction is the best MLP so far (0.4193, near the 0.4197-0.4215 LightGBM
  level). It has an exact two-part explanation, but the part beyond alcohol is small and changes 1% of classes.

### E31: is the E30 chemistry correction explainable feature by feature? (2026-12-14)
- **Goal:** check whether FACE's per-feature story for g is stable, or noise.
- **Setup:** `src/mlp_residual_face_stability.py` (E27 environment). The 15 out-of-fold g networks (5 folds x 3
  seeds, refitted as in E30) are each explained with FACE on 1,000 of their own held-out wines. Stability is
  measured as the Spearman correlation of importance vectors and the sign of each feature's slope. **Null:** in each
  fold, one g is trained on residuals permuted across wines and explained the same way.
- **Results** (`results/mlp_residual_face_{overall,stability,null}.csv`,
  `figures/mlp_face/residual_face_stability.png`; FACE fidelity 1e-6):
  - **The importances are not stable.** The rank correlation between networks is 0.57 from seed to seed and 0.60
    between folds. The null networks agree with each other *more* (0.70).
  - **The magnitudes are close to the null.** The real g's total mean |contribution| is 0.318 against 0.281 for the
    null (output SD 0.078 vs 0.065). Per feature, real / null is 1.03-1.26. The shares are flat (7-12% each), and
    every feature except residual sugar and chlorides reaches rank 1 or 2 in some network.
  - **Only directions survive.** Four features keep their sign in at least 14 of 15 networks:

    | feature | direction | slope (quality points per SD of the feature) | networks with this sign |
    |---|---|---:|---:|
    | fixed acidity | raises quality | +0.032 | 15/15 |
    | free SO2 | raises quality | +0.012 | 14/15 |
    | citric acid | lowers quality | -0.015 | 15/15 |
    | total SO2 | lowers quality | -0.025 | 15/15 |

    The other six features switch sign between networks.
- **Takeaway:** the correction can be explained only as "four small, consistent directions". Its feature
  ranking is no more reliable than one from a network trained on shuffled residuals. Report directions, not ranks.

### E32: residual LightGBM, alcohol baseline + lambda x LightGBM correction (2026-12-14)
- **Goal:** E30 with trees. Does a damped LightGBM correction on top of an alcohol-only LightGBM beat `lgbm_reg`?
  Does allowing interactions with alcohol help?
- **Setup:** `src/residual_lgbm.py`. f is LightGBM regression on alcohol only (`LGBM_BASE`, 800 trees). g is fitted
  to y - f in two variants: `noalc` (the other ten features, strictly additive) and `all` (all 11, so it can use
  alcohol x chemistry interactions). Lambda is nested exactly as in E30.
- **Results** (`results/residual_lgbm_{summary,curve,folds}.csv`, `figures/residual_lgbm/`):

  | model | QWK | vs `lgbm_reg` | folds better |
  |---|---:|---:|---:|
  | g on all 11, lambda nested (0.6-0.8) | 0.4178 | -0.0038 +/- 0.0022 | 0/5 |
  | g on the other ten, lambda nested (0.1-0.8) | 0.4174 | -0.0041 +/- 0.0036 | 0/5 |
  | alcohol baseline only | 0.4165 | -0.0050 | |
  | f + g (lambda = 1), other ten / all 11 | 0.4158 / 0.4151 | -0.0057 / -0.0064 | 0/5 |
  | `lgbm_reg` | 0.4215 | | |

  - Both curves are flat: 0.415-0.419 for lambda in 0-1, falling after 1.1. The nested lambda jumps between folds.
  - On all OOF rows the chosen lambda is 0.0 (`noalc`) and 0.1 (`all`). With those, the correction's SD is 0.007
    and it changes no class. `submissions/residual_lgbm.csv` is in effect the alcohol-only model; do not submit it.
  - Allowing interactions (`all`) gains only 0.0004 over the additive version.
- **Takeaway:** fitting the chemistry to the alcohol residual does not reach `lgbm_reg`, and neither do the E14
  stacked models. A jointly fitted model is better than any sequential baseline + correction, and the gain from the
  other ten features stays within noise.

### E33: an ensemble of four LightGBM models split into alcohol-only and no-alcohol (2026-12-14)
- **Goal:** blend a LightGBM regressor and a LightGBM classifier, each fitted twice: once on alcohol alone and once
  on the other ten features. Score the blend and explain it with SHAP.
- **Setup:** `src/split_ensemble.py`. Four members with the `lgbm_reg` / `lgbm_clf` settings (`LGBM_BASE`; 800 / 600
  trees): `split_reg_alc`, `split_reg_noalc`, `split_clf_alc`, `split_clf_noalc` (the classifier's score is its expected
  class). The same base folds (seed 42) are used, the `ensemble.py` combiners are scored with the same nested CV
  (outer seed 2026), and each method is compared fold by fold with `lgbm_reg`. Every member sees either alcohol or
  the other ten features, never both, so any blend is additive: f(alcohol) + g(other ten), with no interactions.
- **Results** (nested CV, `results/split_ensemble_cv.csv`):

  | method | QWK | vs `lgbm_reg` | folds better |
  |---|---:|---:|---:|
  | `lgbm_reg` (all 11 features, reference) | **0.4215** | | |
  | NNLS over the 4 split models + `lgbm_reg` + `lgbm_clf` | 0.4190 | -0.0026 +/- 0.0026 | 1/5 |
  | NNLS over the 2 alcohol-only models | 0.4183 | -0.0032 +/- 0.0017 | 0/5 |
  | classifier, alcohol only | 0.4168 | -0.0047 | 0/5 |
  | regression, alcohol only | 0.4165 | -0.0050 | 0/5 |
  | **NNLS over the 4 split models** | 0.4164 | -0.0052 +/- 0.0021 | 0/5 |
  | hill climbing over the 4 | 0.4112 | -0.0104 | 0/5 |
  | plain average of the 4 z-scores | 0.3526 | -0.0689 | 0/5 |
  | regression / classifier, no alcohol | 0.1506 / 0.1471 | | |

  - The two alcohol-only models correlate at 1.00, as do the two no-alcohol models (0.97). The alcohol and
    no-alcohol halves correlate at only 0.29-0.30, so the blend does get diverse members, but the no-alcohol half
    carries almost no signal of its own.
  - NNLS weights on all OOF rows (`results/split_ensemble_weights.csv`): alcohol-only classifier 0.333, no-alcohol
    regressor 0.031, and 0 for the other two. Per point of each member's own score, that is 0.97 for the alcohol
    classifier and 0.23 for the no-alcohol regressor.
  - The plain average gives the no-alcohol half the same weight as alcohol, which costs 0.07 QWK.
  - `submissions/ens_split_nnls.csv` predicts only classes 5-7 (5,366 / 2,378 / 2,256): the cut points never reach
    class 8. Not submitted.
- **SHAP** (`results/split_ensemble_shap_importance.csv`, `figures/split_ensemble/`; 1,000 test wines). The blend's
  SHAP value for each feature is the weighted sum of the members' SHAP values (each divided by that member's OOF
  SD). It adds up to the blend score to 5e-15.
  - Alcohol-only members: exact. A one-feature model's whole deviation from the background mean goes to alcohol.
  - No-alcohol regressor: path-dependent TreeSHAP (error 3e-14). The interventional mode casts the data to float32,
    and because LightGBM's split thresholds sit exactly on data values, that moved predictions by up to 0.014.
  - No-alcohol classifier: permutation SHAP on the expected-class function (100 background wines, error 8e-6).
    TreeSHAP's multiclass probability mode was not additive here (error 0.2). It has weight 0, so it does not reach
    the blend.
  - Blend importance: alcohol 81% (mean |SHAP| 0.281), total SO2 5.2%, fixed acidity 2.8%, free SO2 2.6%,
    sulphates 2.4%. `lgbm_reg` gives alcohol 67% (E08). The alcohol part moves a prediction by 0.281 on average and
    the other ten features together by 0.023.
  - The alcohol curve is the E08 staircase: about -0.27 below 10%, +0.08 in [10, 11), +0.48 in [11, 12) and +0.75
    above 12%.
  - On their own, both no-alcohol members rank total SO2 first (0.08), then fixed acidity and free SO2 (0.04), as
    in E28. Total SO2 is the best stand-in for alcohol among the ten.
- **Takeaway:** splitting the features does not help. The blend reduces to the alcohol-only classifier plus a small
  correction from the other features, and scores 0.4164, below `lgbm_reg` on 5/5 folds. That is the cost of having no
  alcohol x chemistry interactions. In return, the explanation is very clean: alcohol's step curve plus a small
  additive correction. It is no better than the alcohol-only models, which is consistent with E13 and E14.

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

### E35: linear and polynomial regression on alcohol alone (2026-12-14)
- **Goal:** does a plain linear model on alcohol do as well as the tree, and does a polynomial capture more?
- **Setup:** `src/alcohol_linear.py`. Least squares of quality on alcohol, degrees 1-5 (standardised alcohol), with
  the E34 protocol, paired with the depth-3 alcohol tree (min leaf 100). One more variant chooses the degree
  inside each outer fold.
- **Results** (`results/alcohol_linear_{cv,summary,coefs}.csv`, `figures/alcohol_linear.png`):

  | model | QWK | vs depth-3 tree | folds better than the tree |
  |---|---:|---:|---:|
  | linear (degree 1) | 0.4164 +/- 0.008 | -0.0004 | 0/5 |
  | degree 2 | 0.4164 | -0.0004 | 1/5 |
  | degree 3 | 0.4171 | +0.0003 | 2/5 |
  | degree 4 | 0.4162 | -0.0006 | 2/5 |
  | degree 5 | 0.4152 | -0.0016 | 2/5 |
  | degree chosen inside CV (3-5) | 0.4173 | +0.0005 | 3/5 |
  | depth-3 tree | 0.4168 | | |

  - **The fitted line:** quality = 5.59 + 0.36 x (alcohol - 10). Each % of alcohol adds 0.36 quality, the average
    step height.
  - **Why a line is enough:** QWK sees only the order of the predictions and the cut points, and a line keeps
    alcohol's order. The linear model is therefore "cut alcohol at 5 places", and the fitted cut points land at 10
    and 11%. It cannot model the dip above about 12.7% and never predicts class 8. Extrapolating below the data, it
    predicts class 3 for a handful of very-low-alcohol wines.
  - Degree 3 and above bend down above 12.5% (degree 3: class 6 again from 13.8%), but they shoot upward below 9%,
    where there are almost no wines. That costs no QWK but would mislead as an explanation.
  - `submissions/alcohol_linear.csv` (degree 3) has not been submitted.
- **Takeaway:** one coefficient on alcohol gives 0.416, about 0.005 below `lgbm_reg` under the ensemble protocol.
  That is the whole gap between the simplest possible model and the best one.

### E36: isotonic regression on alcohol alone (2026-12-14)
- **Goal:** fit the best non-decreasing function of alcohol, with no depth, degree or step positions to choose.
- **Setup:** `src/alcohol_isotonic.py`. scikit-learn `IsotonicRegression(out_of_bounds="clip")` with the E34/E35
  protocol, paired with the depth-3 alcohol tree, the linear model and the cubic.
- **Results** (`results/alcohol_isotonic_{cv,summary,steps}.csv`, `figures/alcohol_isotonic.png`):

  | model | QWK | vs depth-3 tree | predicts |
  |---|---:|---:|---|
  | **isotonic** | **0.4168 +/- 0.008** | 0.0000 (identical on 5/5 folds) | 5, 6, 7 |
  | depth-3 tree | 0.4168 | | 5, 6, 7 |
  | linear | 0.4164 | -0.0004 | 3, 5, 6, 7 |
  | cubic | 0.4171 | +0.0003 | 5, 6, 7, 8 |

  - The fit has 13 steps that group into the familiar bands: 5.35-5.38 below 10%, 5.74-5.77 for 10-11%, 6.14-6.18
    for 11-12%, and 6.45 from 12%. The big jumps land at exactly 10.0, 11.0 and 12.0, found without being told
    where to look.
  - With a single feature the cut points decide everything, and every model puts them at 10% and 11%. That is why
    isotonic and the tree agree fold for fold.
  - It can only go up, so the 12%+ band is one step at 6.45, pooling the peak at 12-12.6% (about 6.5) with the dip
    at 13%+ (about 6.0). That step is below the 7|8 cut point (6.67), so class 8 is never predicted.
  - scikit-learn interpolates linearly between neighbouring training values, so the steps are slightly sloped.
  - `submissions/alcohol_isotonic.csv` was submitted as S7 (public LB 0.4341, 0.0118 below S5). It differs from S5
    only in the 12.0-12.6 % band, so the gap is the value of predicting class 8 there.
- **Takeaway:** the best monotone function of alcohol is a staircase at whole numbers. Four different alcohol-only
  models (tree, line, polynomial, isotonic) all score 0.416-0.417, so that is the ceiling for alcohol alone,
  whatever shape the model takes.

### E37: one tree per feature, then one tree on their outputs (2026-12-14)
- **Goal:** give a final tree every feature's best one-feature summary and see what it uses.
- **Setup:** `src/feature_trees.py`.
  - **Level 1:** one `DecisionTreeRegressor` per feature (depth 3, min leaf 100, the E34 setting), turning that
    feature into a predicted quality. The scores are out of fold on the base folds (seed 42); the test scores come
    from trees fitted on all of train.
  - **Level 2:** one tree on the 11 scores, scored like the ensembles: outer folds seed 2026, depth (2-6) and min
    leaf (50-400) chosen by 4-fold inner OOF QWK, cut points fitted on the inner OOF scores.
  - **Compared on the same outer folds:** a linear regression on the 11 scores, the level-1 alcohol score alone
    (= the E34 tree) and `lgbm_reg` (cut points only, as in `ensemble.py`).
- **Level 1** (`results/feature_trees_level1.csv`, `figures/feature_trees_level1.png`; QWK alone is OOF with cut
  points fitted on the same rows, for ranking only):

  | feature | QWK alone | what its tree learned |
  |---|---:|---|
  | alcohol | 0.417 | the staircase at 10, 11 and 12%, and the dip above 12.65% |
  | total SO2 | 0.106 | a steady fall: about 5.7 below 40, 5.35 above 110 |
  | fixed acidity | 0.082 | U-shape: low around 7-8, higher at both ends |
  | sulphates | 0.058 | peak around 0.7-0.9 |
  | free SO2 / residual sugar | 0.046 / 0.045 | nearly flat / a slight rise above 3 |
  | density / citric acid | 0.034 / 0.033 | a slight fall (it tracks alcohol) / a slight rise above 0.45 |
  | chlorides / volatile acidity / pH | 0.020 / 0.005 / 0.000 | flat |

  The non-alcohol trees move quality only within about 5.4-5.9; alcohol's covers 5.35-6.5. The order matches E15.
- **Results** (nested CV, `results/feature_trees_{cv,summary}.csv`):

  | model | QWK | vs `lgbm_reg` | vs alcohol tree |
  |---|---:|---:|---:|
  | `lgbm_reg` | **0.4215** | | +0.0047 (better on 5/5) |
  | **stacked trees** (11 one-feature trees -> final tree) | 0.4174 +/- 0.007 | -0.0041 (worse on 5/5) | +0.0006 (better on 2/5) |
  | alcohol tree alone | 0.4168 | -0.0047 | |
  | linear regression on the 11 scores | 0.4165 | -0.0051 | -0.0003 |

  - The CV chose shallow final trees: depth 2 with 4 leaves on 3 of 5 folds (alcohol splits only), and depth 3-4
    on the other two.
  - The linear weights on the scores are alcohol 0.98, sulphates 0.39, total SO2 0.22, and the rest within +/-0.16.
- **The final tree** (depth 3, min leaf 200, 8 leaves; `figures/feature_trees_meta.png`,
  `results/feature_trees_meta_leaves.csv`):
  - Its first two levels split only on the alcohol score, at the band boundaries. The alcohol score carries 99.2%
    of the tree's error reduction.
  - The third level splits on three other scores, and only one of those splits changes a class:
    - sulphates, below 10% alcohol: 5.37 vs 5.43, class 5 both ways;
    - citric acid, 11-12%: 6.27 vs 6.16, class 7 both ways;
    - pH, 12-12.65%: 6.43 (class 7, 335 wines) vs 6.64 (class 8, 222 wines).
  - `submissions/feature_trees.csv` (152 test wines predicted 8) has not been submitted.
- **Takeaway:** given every feature's best one-feature tree, the final tree is the alcohol tree plus a pH split that
  decides 7 vs 8 for about 560 top-band wines. It does not reach LightGBM. That model's extra 0.004 comes from many
  small adjustments across hundreds of trees, which a few splits on summarised scores cannot reproduce.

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

### E39: class rebalancing for the alcohol-only tree and isotonic models (2026-12-15)
- **Question:** E17 found that every common imbalance fix lowers QWK for LightGBM on all 11 features. Does the same
  hold for the alcohol-only models, where the picture is simplest (one feature, a handful of leaves)?
- **Setup:** `src/alcohol_imbalance.py` (about 1 minute). Base models, all on alcohol alone: the E34 tree (depth 3,
  min leaf 100), the E38 isotonic model (floor 0.2, cap 12.65), and a classifier tree with the same shape scored by
  its expected class. Rebalancing variants:
  - `w_sqrt`: sample weights (n_max / n_class)^0.5.
  - `w_balanced`: sample weights n / (6 n_class), so every class carries the same total weight.
  - `smote`: every class oversampled to the majority size. With one feature, SMOTE places a synthetic wine between a
    wine's alcohol and one of its 5 nearest same-class neighbours. Training folds only.
  - `cuts_bal_acc`: the unweighted score with cut points fitted for balanced accuracy instead of QWK.
  - `argmax`: the classifier tree's most likely class, with no cut points, with and without balanced weights.

  Isotonic regression takes the weights through PAV and a weighted mean above the cap. E38 protocol: 15 outer folds,
  cut points on 4-fold inner OOF scores, paired against the unweighted tree. Recall and precision are pooled over the
  held-out rows of each seed and averaged over the 3 seeds.
- **Results** (`results/alcohol_imbalance_{folds,summary,leaves}.csv`, `figures/alcohol_imbalance.png`):

  | variant | QWK (15 folds) | vs tree | folds better / worse | balanced acc. | recall 3-4 | recall 8 | predicted 3-4 / 8 per seed |
  |---|---:|---:|---|---:|---:|---:|---:|
  | tree | 0.4172 | | | 0.281 | 0.000 | 0.015 | 0 / 111 |
  | tree, `w_sqrt` | 0.4148 | -0.0024 | 0 / 4 | 0.283 | 0.001 | 0.007 | 30 / 40 |
  | tree, `w_balanced` | 0.3685 | -0.0487 | 0 / 15 | 0.259 | 0.003 | 0.025 | 69 / 138 |
  | tree, SMOTE | 0.3735 | -0.0437 | 1 / 14 | 0.259 | 0.009 | 0.029 | 145 / 220 |
  | tree, balanced-accuracy cut points | 0.4168 | -0.0004 | 1 / 2 | 0.284 | 0.000 | 0.000 | 0 / 0 |
  | isotonic | 0.4189 | +0.0018 | 10 / 3 | 0.282 | 0.000 | 0.047 | 1 / 218 |
  | isotonic, `w_sqrt` | 0.4186 | +0.0014 | 10 / 4 | 0.281 | 0.000 | 0.051 | 1 / 243 |
  | isotonic, `w_balanced` | 0.4091 | -0.0081 | 8 / 5 | 0.280 | 0.001 | 0.018 | 40 / 99 |
  | isotonic, SMOTE | 0.4109 | -0.0063 | 4 / 3 | 0.281 | 0.001 | 0.015 | 40 / 92 |
  | classifier tree | 0.4170 | -0.0002 | 2 / 3 | 0.280 | 0.000 | 0.018 | 0 / 150 |
  | classifier tree, `w_balanced` | 0.3871 | -0.0301 | 0 / 15 | 0.267 | 0.002 | 0.000 | 48 / 0 |
  | classifier tree, argmax | 0.3646 | -0.0526 | 0 / 15 | 0.242 | 0.000 | 0.000 | 0 / 0 |
  | classifier tree, `w_balanced`, argmax | 0.1774 | -0.2398 | 0 / 15 | 0.287 | 0.216 | 0.007 | 2517 / 124 |

  - **Rebalancing does not raise the per-class metrics.** Balanced accuracy stays at 0.26-0.29 in every variant,
    and recall for classes 3-4 stays at or below 0.01 everywhere except the balanced argmax. With alcohol as the only
    feature, classes 3-4 sit inside class 5's alcohol range, so no weighting can separate them.
  - **The cost grows with the strength of the rebalancing.** `w_sqrt` is close to free (the isotonic rule does not
    change at all), `w_balanced` and SMOTE cost 0.006-0.049. Weights pull each leaf's mean towards the rare classes;
    the cut points then follow the new score, and the rule fitted on all of train becomes non-monotone. The balanced
    tree reads 3 below 9.06 %, then 5, 6, 5, 7, 6, 7, and the SMOTE tree switches class seven times. The isotonic
    model resists this better because PAV keeps it monotone.
  - **The only variant that finds classes 3-4 is useless.** The balanced classifier with argmax raises recall for 3-4
    to 0.22, but it labels about 2,500 wines per seed (17 %) as 3-4 with 5 % precision, and its rule sends
    10.46-10.96 % alcohol to class 3. QWK falls to 0.18.
  - **Balanced-accuracy cut points** keep the tree's three classes and score the same as QWK cut points: the score
    is the bottleneck, not the cut-point objective.
- **Takeaway:** as in E17, rebalancing trades QWK for nothing. The rare classes are not under-weighted; they are
  indistinguishable from class 5 on alcohol. The unweighted models with QWK cut points stay the choice, and S5 is
  unchanged.

### E40: does total SO2 (or pH) have a staircase like alcohol? (2026-12-14)
- **Goal:** the alcohol-only models mix up 5 and 6 (2,815 true 6s sit below 9.98 % alcohol, where 5s are 63 % of
  wines). After alcohol, the largest 5-vs-6 mean gaps are total SO2 (-0.18 SD) and pH (+0.10 SD). Check whether
  either has a step shape, whether a straight line is enough for total SO2, and whether it helps once alcohol is known.
- **Setup:** `src/tsd_linear.py`. Decile means of alcohol, total SO2 and pH. One-feature fits on total SO2 (linear,
  log, hinge at 45 mg/L, linear + hinge, decreasing isotonic), pH and alcohol, and the E38 isotonic alcohol score plus
  linear total SO2 in one linear regression. A weighted blend, w x alcohol isotonic + (1 - w) x total SO2 line,
  with w in [0, 1] fitted by least squares on 5-fold OOF predictions inside each training set (a mean ensemble would
  fix w = 0.5, which gives total SO2 far too much weight). E38 protocol: 15 outer folds, cut points on 4-fold inner OOF scores.
- **Results** (`results/tsd_linear_{bins,folds,summary,within_alcohol}.csv`, `figures/tsd_linear.png`):

  | model | QWK (15 folds) | out-of-fold R^2 |
  |---|---:|---:|
  | total SO2 linear | 0.099 | 0.0107 |
  | total SO2 log / hinge 45 / linear + hinge | 0.102 / 0.103 / 0.102 | 0.008 / 0.010 / 0.011 |
  | total SO2 isotonic | 0.101 | 0.0110 |
  | pH linear | 0.002 | -0.0002 |
  | alcohol linear | 0.4162 | 0.161 |
  | E38 alcohol isotonic | 0.4189 | 0.179 |
  | alcohol isotonic + linear total SO2 | 0.4181 (-0.0009 +/- 0.003, better on 4/15) | 0.1795 |
  | blend, learned w (w = 0.982) | 0.4187 (-0.0003, better on 4/15) | 0.1792 |

  - **Alcohol** is the only staircase: decile means 5.37-5.39 up to 9.8 %, then 5.61, 5.73, 5.88, 6.16, 6.32.
  - **Total SO2** is flat at about 5.70 up to 45 mg/L, then slides to 5.43 in the top decile (66-278 mg/L).
    A straight line (-0.035 quality per 10 mg/L) fits as well as the hinge or isotonic fits.
  - **pH** has no shape: decile means 5.59-5.69 with no trend.
  - Most of the total SO2 slope is alcohol: the two correlate (Spearman -0.16), and next to the alcohol score the
    SO2 coefficient shrinks from -0.0035 to -0.0007. Inside alcohol quintiles, its Spearman with quality is -0.00 to
    -0.07.
  - The learned blend weight is w = 0.976-0.989 across the 15 outer training sets: total SO2 gets about 2 % of the
    weight. That is the same small correction as the regression (-0.0035 x 0.018 = -0.00006 per mg/L, against
    -0.0007), and it is just as useless.
  - A first try with cut points fitted in-sample showed +0.009 QWK for adding total SO2. With nested cut points the
    gain is gone.
- **Takeaway:** a straight line is the right model for total SO2, but it explains about 1 % of the variance and adds
  nothing once alcohol is known. No second feature separates 5 from 6. The 5-vs-6 confusion is overlap in the data,
  not a model that is missing a shape.

### E41: other losses for the alcohol-only tree and isotonic regression (2026-12-15)
- **Question:** E34-E39 train both alcohol-only models on squared error, and QWK enters only through the cut points.
  Does an ordinal, calibration or QWK-cost loss give a better score?
- **Setup:** `src/alcohol_losses.py` (about 10 s). All trees are depth 3 with min leaf 100. All isotonic fits use the
  E38 floor 0.2 and cap 12.65. E38 protocol: 15 outer folds, cut points on 4-fold inner OOF scores, each variant
  paired against the MSE model of its own family. `qwk_direct` is each loss's own decision with no cut points.
  - **1, CORAL:** five targets 1[quality > k]. `tree_coral` fits one log-loss classifier tree per target.
    `tree_cum_brier` fits one multi-output tree on all five, which minimises the summed cumulative Brier score
    (= squared EMD); its leaves are rank-consistent by construction. `iso_coral` fits one isotonic fit per target.
    The score is sum_k P(c > k).
  - **2, calibration:** a classifier tree on log loss (`tree_logloss`) or Gini (= Brier; `tree_gini`), scored by its
    expected class. For isotonic regression, option 2 is the same model as option 1: PAV gives the minimiser of every
    proper scoring rule at once, so per-threshold isotonic fits are already the calibrated P(c > k).
  - **3, QWK cost:** `tree_cost` is a hand-written one-feature tree whose impurity is the QWK numerator cost of the
    node's best single class, min_j sum (c - j)^2. `iso_cost` is the best monotone step function from alcohol onto
    integer classes under that cost, solved exactly by dynamic programming (checked against brute force).
    `tree_mae` and `iso_l1` use the cost |c - j|. `tree_qwk_w` and `iso_qwk_w` refit MSE with class weights
    E_J[(c - J)^2], the cost each class carries in the QWK denominator (classes 3 and 8 weigh about 4-8x class 5).
- **Results** (`results/alcohol_losses_{folds,summary,rules}.csv`, `figures/alcohol_losses.png`):

  | variant | loss | QWK (15 folds) | vs MSE | folds better / worse | QWK direct |
  |---|---|---:|---:|---|---:|
  | tree_mse (E34) | squared error | 0.4172 | | | 0.345 |
  | tree_coral | 1 CORAL | 0.4170 | -0.0002 +/- 0.002 | 3 / 2 | 0.356 |
  | tree_cum_brier | 1 CORAL (shared tree) | 0.4171 | -0.0001 +/- 0.002 | 3 / 4 | 0.364 |
  | tree_logloss | 2 log loss | 0.4171 | -0.0001 +/- 0.002 | 3 / 3 | 0.365 |
  | tree_gini | 2 Brier | 0.4170 | -0.0002 +/- 0.002 | 2 / 3 | 0.365 |
  | tree_qwk_w | 3 QWK weights | 0.4135 | -0.0037 +/- 0.006 | 0 / 5 | 0.358 |
  | tree_mae | 3 absolute cost | 0.3696 | -0.048 | 0 / 15 | 0.357 |
  | tree_cost | 3 squared cost, integer leaves | 0.2980 | -0.119 | 0 / 15 | 0.313 |
  | iso_mse (E38) | squared error | 0.4189 | | | 0.341 |
  | iso_coral | 1 CORAL = 2 calibration | 0.4180 | -0.0009 +/- 0.002 | 3 / 6 | 0.357 |
  | iso_qwk_w | 3 QWK weights | 0.4190 | +0.0000 +/- 0.003 | 4 / 4 | 0.358 |
  | iso_l1 | 3 absolute cost | 0.3702 | -0.049 | 0 / 15 | 0.357 |
  | iso_cost | 3 squared cost, integer classes | 0.3440 | -0.075 | 0 / 15 | 0.341 |

  - **Losses 1 and 2 change nothing.** On all of train, the CORAL, shared-cumulative, log-loss and Gini trees choose
    the same splits as the MSE tree and give the same rule (5 / 6 from 9.98 % / 7 from 10.96 %). Their 15-fold
    differences, at most 0.0002, are noise. With one feature and 60 distinct alcohol values, every reasonable loss
    finds the same steps. The isotonic CORAL fit adds a class-4 region below 8.8 % and is 0.0009 worse.
  - **These losses do improve the direct decision** (0.345 to 0.356-0.365 without cut points). This matches E18:
    the gain from an ordinal loss is the gain that the QWK cut points already provide.
  - **Integer-valued fits lose badly.** A node impurity that charges the cost of one class per leaf is flat: the
    cost tree stops after a single split (5 below 9.95 %, 6 above), because further splits do not change any leaf's
    best class. `iso_cost` keeps its steps (5 / 7 from 10 % / 8 from 12.2 %), but a 2-4 level score leaves the cut
    points nothing to rank. Absolute cost (medians) cannot express the means' 0.3-step staircase and loses 0.05.
  - **QWK-denominator weights** act as a mild rebalancing (cf. E39 `w_sqrt`): they cost the tree 0.004 and leave
    isotonic unchanged, moving the class-8 band down from 12.6 % to 12.4 %.
- **Takeaway:** for a one-feature model, the loss only matters through the score it leaves for the cut points. Any
  loss that gives a continuous, mean-like score (MSE, CORAL, log loss, Brier) lands on the same staircase. Losses
  that predict integer classes or medians throw away the in-between information the cut points need. Squared error
  plus QWK-tuned cut points stays the choice; S5 is unchanged.

### E42: Confidence-Aware Learning (CE + Correctness Ranking Loss) on the alcohol-only models (2026-12-15)
- **Question:** does CAL (Moon et al., ICML 2020) help the alcohol-only tree or isotonic model? CAL adds a
  Correctness Ranking Loss to cross-entropy, max(0, -sign(c_i - c_j)(kappa_i - kappa_j) + |c_i - c_j|), where kappa
  is the max class probability and c_i is the fraction of training steps in which wine i was classified correctly.
  Wines that are often right should get higher confidence than wines that are often wrong.
- **Setup:** `src/alcohol_cal.py` (about 1 minute). c_i is a training history, so a greedy tree or PAV cannot use the
  loss. Both models were rebuilt as gradient-trained classifiers with the same structure:
  - **tree:** the E34 leaves (fitted on each training fold) with 6 free class logits per leaf.
  - **monotone:** the isotonic analogue. Alcohol is floored to 0.2, and a score f(bin) can only rise up to the
    12.65 % cap, with a free value above it. The link is cumulative-logit, P(c > k) = sigmoid(f - theta_k).

  Training: lambda = 0 (CE only), 0.5, 1 (the paper's default) and 2. Adam lr 0.05 with cosine decay, batch 128,
  30 epochs; pairs are formed by rolling the shuffled minibatch, as in the paper. Without the decay, the CE-only tree
  missed the leaf frequencies by up to 0.067; with it, by 0.002. E38 protocol: 15 folds, nested cut points on the
  expected class. Besides QWK, the script reports excess AURC (the risk-coverage area of argmax errors above a perfect
  ranking; lower is better; CAL's own target) and held-out cross-entropy.
- **Results** (`results/alcohol_cal_{folds,summary}.csv`, `figures/alcohol_cal.png`):

  | model | lambda | QWK (15 folds) | vs CE | folds better / worse | excess AURC | held-out CE |
  |---|---:|---:|---:|---|---:|---:|
  | tree | 0 (CE) | 0.4173 | | | 0.2970 | 1.0615 |
  | tree | 0.5 | 0.4175 | +0.0002 +/- 0.001 | 1 / 0 | 0.2971 | 1.0618 |
  | tree | 1 | 0.4171 | -0.0002 +/- 0.001 | 0 / 1 | 0.2970 | 1.0622 |
  | tree | 2 | 0.4174 | +0.0001 +/- 0.001 | 1 / 0 | 0.2971 | 1.0632 |
  | monotone | 0 (CE) | 0.4192 | | | 0.3021 | 1.0787 |
  | monotone | 0.5 | 0.4185 | -0.0007 +/- 0.002 | 3 / 6 | 0.3020 | 1.0788 |
  | monotone | 1 | 0.4190 | -0.0003 +/- 0.002 | 4 / 5 | 0.3015 | 1.0790 |
  | monotone | 2 | 0.4187 | -0.0005 +/- 0.003 | 2 / 6 | 0.3011 | 1.0796 |

  - **QWK does not move:** every change is within +/-0.0007, with fold SDs of 0.001-0.003.
  - **There is almost nothing for CRL to fix.** These models give one confidence per leaf or bin (8 levels for the
    tree, about 20 for the monotone model). Every wine in a group gets the same argmax, so c_i only records whether
    a wine's class equals its group's argmax. Under CE, each group's confidence is already the share of its wines
    with that class, which is the group's own accuracy, so CE already ranks the groups by how often they are right.
    The remaining excess AURC (about 0.30) comes from ties inside groups, which no loss can split without another
    feature.
  - CRL's only visible effect is on the monotone model: it lowers excess AURC by up to 0.001 at lambda = 2 and
    raises held-out cross-entropy by 0.001. It trades calibration for confidence ranking, as the paper describes,
    at a scale too small to matter.
- **Takeaway:** CAL is designed for networks whose confidence varies wine by wine and is overconfident. A
  one-feature, piecewise-constant model fitted by frequencies is already calibrated and already ranked by its groups'
  accuracy, so CAL changes neither QWK nor confidence ranking in any useful way. S5 is unchanged.

### E43: LinearSVR on alcohol alone (2026-12-15)
- **Question:** does a linear support-vector regression (epsilon-insensitive loss) on alcohol do better than the
  least-squares line of E35, and does it stay explainable?
- **Setup:** `src/alcohol_svr.py` (about 10 s). Alcohol is standardised inside a pipeline. LinearSVR minimises
  0.5 w^2 + C sum max(0, |y - f(x)| - epsilon): errors inside the epsilon tube cost nothing and larger ones grow
  linearly, so the fit is median-like. Variants: epsilon 0 and 0.5 with C = 1, strong shrinkage (C = 0.01), and the
  squared epsilon-insensitive loss (ridge-like). E38 protocol: 15 outer folds, cut points on 4-fold inner OOF scores,
  paired against the depth-3 alcohol tree. OLS (= E35 degree 1) and E38 isotonic are references.
- **Results** (`results/alcohol_svr_{folds,summary}.csv`):

  | model | QWK (15 folds) | vs tree | folds better / worse | vs OLS | fitted line |
  |---|---:|---:|---|---:|---|
  | depth-3 tree (E34) | 0.4172 | | | +0.0010 | |
  | isotonic (E38) | 0.4189 | +0.0018 | 10 / 3 | +0.0027 | |
  | OLS (E35 degree 1) | 0.4162 | -0.0010 | 1 / 9 | | 5.59 + 0.36 (alc - 10) |
  | LinearSVR eps 0, C 1 | 0.4165 | -0.0007 | 2 / 7 | +0.0003 | 5.42 + 0.53 (alc - 10) |
  | LinearSVR eps 0.5, C 1 | 0.4155 | -0.0017 | 3 / 8 | -0.0007 | 5.66 + 0.31 (alc - 10) |
  | LinearSVR eps 0, C 0.01 | 0.4153 | -0.0019 | 3 / 10 | -0.0010 | 5.37 + 0.53 (alc - 10) |
  | LinearSVR squared loss | 0.4162 | -0.0010 | 1 / 9 | 0.0000 | 5.59 + 0.36 (alc - 10) |

  - **All variants are the same model under QWK.** With one feature, every line with a positive slope keeps
    alcohol's order, and the cut points see only that order. Each SVR is therefore "cut alcohol at 5 places", like
    E35 OLS. The differences (at most 0.002) come from where the inner-OOF cut points land, not from the loss.
  - **The loss changes only the coefficients.** The L1 fit (epsilon 0) has a steeper slope (0.53 per % alcohol)
    than OLS (0.36), because it fits the median quality, which jumps from 5 to 6 around 10-11 %. The squared-loss
    SVR reproduces OLS exactly.
  - **Explainable:** yes, as much as OLS. One intercept and one slope, "each % of alcohol adds about 0.36-0.53
    quality", and the cut points turn the line into alcohol thresholds. It shares OLS's limit: it cannot model the
    dip above about 12.7 %, so it predicts almost no class 8 with epsilon 0 (about 1 wine per seed), against 218
    for isotonic.
- **Takeaway:** LinearSVR adds nothing over OLS on alcohol alone, and both stay below the isotonic step function.
  S5 is unchanged.

### E44: HistGradientBoostingRegressor (alcohol only and all features), LinearSVR on all features (2026-12-15)
- **Question:** does scikit-learn's HistGradientBoostingRegressor match the alcohol-only models and `lgbm_reg`, and
  does LinearSVR do better than Ridge on all 11 features? Which of them stay explainable?
- **Setup:** `src/hgb_svr.py` (about 3 minutes). HGB uses the `lgbm_reg` settings (lr 0.01, 7 leaves, min leaf 100,
  L2 5, 800 trees, no early stopping; HGB has no row or column subsampling). `hgb_alc_mono` adds a monotone
  increasing constraint on alcohol. LinearSVR (C = 1) runs on standardised features with epsilon 0 or 0.5;
  `svr_all_steps` adds the 0/1 indicators alcohol >= 10, 11, 12. E38 protocol: 15 outer folds, cut points on 4-fold
  inner OOF scores. Alcohol-only variants are paired against the depth-3 tree, all-feature variants against
  `lgbm_reg`.
- **Results** (`results/hgb_svr_{folds,summary,coefs}.csv`):

  | features | model | QWK (15 folds) | vs reference | folds better / worse | predicted class 8 per seed |
  |---|---|---:|---:|---|---:|
  | alcohol | depth-3 tree (E34, reference) | 0.4172 | | | 111 |
  | alcohol | isotonic (E38) | 0.4189 | +0.0018 | 10 / 3 | 218 |
  | alcohol | HGB | 0.4165 | -0.0007 +/- 0.002 | 3 / 3 | 63 |
  | alcohol | HGB, monotone in alcohol | 0.4158 | -0.0014 +/- 0.002 | 0 / 5 | 0 |
  | all | `lgbm_reg` (reference) | 0.4193 | | | 197 |
  | all | HGB | 0.4197 | +0.0004 +/- 0.005 | 10 / 5 | 253 |
  | all | Ridge | 0.4050 | -0.0143 +/- 0.005 | 0 / 15 | 0 |
  | all | LinearSVR eps 0 | 0.4067 | -0.0126 +/- 0.005 | 0 / 15 | 0 |
  | all | LinearSVR eps 0.5 | 0.4126 | -0.0067 +/- 0.004 | 1 / 14 | 0 |
  | all | LinearSVR eps 0 + alcohol steps | 0.3721 | -0.0472 +/- 0.009 | 0 / 15 | 593 |

  - **HGB = LightGBM.** Both are histogram gradient boosting, and with the same settings they agree within fold
    noise (+0.0004 +/- 0.005 on all features). On alcohol alone, HGB lands on the same staircase as the tree. The
    monotone constraint costs a little because it forbids the dip above about 12.7 % and then never predicts class 8.
  - **LinearSVR beats Ridge but not the trees.** All linear models put almost all the weight on alcohol (0.29-0.48 per
    SD; every other feature is below 0.045). They cannot fit the steps at 10, 11 and 12 % or the dip at the top, so
    they lose 0.007-0.014 to `lgbm_reg` in every fold. Epsilon 0.5 does best among them: its tube ignores the
    +/-0.5 label noise around each class, which flattens the line (alcohol 0.29 per SD against 0.48 at epsilon 0).
  - **Adding steps breaks the L1 fit.** With the three alcohol indicators, the median fit sets every chemistry
    coefficient to 0 and the >= 11 step to 0, and predicts exactly 5, 6 or 7 for every wine (8108 / 6146 / 746 wines
    on all of train). Cut points cannot split ties, so the model can output only three classes. The median of an
    integer label is itself an integer, which is the E41 finding again: median-like losses leave the cut points
    nothing in between to work with.
  - **Explainability:** LinearSVR is as explainable as Ridge (one weight per feature; table in
    `hgb_svr_coefs.csv`), and it tells the same story: alcohol, then a small negative total SO2 effect. HGB is a
    black-box ensemble of 800 trees like `lgbm_reg`, explainable only after the fact (SHAP, as in
    `src/explain_shap.py`). On alcohol alone it adds nothing over the 8-leaf tree or isotonic step function, which
    are readable directly.
- **Takeaway:** HGB is a drop-in replacement for LightGBM with the same score, and LinearSVR is a slightly better
  linear baseline than Ridge but still about 0.007 below the boosted models. Neither changes the choice of S5.

### E45: IsolationForest to flag likely-wrong predictions, with a fallback (2026-12-15)
- **Question:** can an IsolationForest find the wines the alcohol tree gets wrong? If it can, re-predicting the
  flagged wines (a safer class, the runner-up class, or a second model) should raise QWK.
- **Setup:** `src/alcohol_isoforest.py` (about 20 s). Base model: the E34 depth-3 alcohol tree (S5). On each outer
  training set, an IsolationForest (300 trees) is fitted on all 11 features; the q % most anomalous held-out wines
  (q = 2-50 %) get a fallback prediction:
  - `to_middle`: the class of the median training score; `step_in` / `step_out`: one class toward / away from it;
  - `second_choice`: the class on the other side of the nearest cut point (the score's runner-up class);
  - `swap_gb`: the prediction of an 11-feature HistGradientBoostingRegressor (depth 3, lr 0.05, 200 iterations,
    min leaf 40; a fast stand-in for `lgbm_reg`) with its own inner-OOF cut points;
  - `swap_gb_random`: control, the same number of wines chosen at random (mean of 20 draws) and swapped to that model.

  E38 protocol: 15 outer folds, cut points from 4-fold inner OOF scores, paired against the tree.
- **Detector quality:** AUC of the anomaly score is 0.526 for "prediction wrong", 0.576 for "off by 2+ classes" and
  0.523 for "true class 3, 4 or 8". The flagged wines are hardly more often wrong than the rest:

  | flagged | error rate, flagged | error rate, rest |
  |---:|---:|---:|
  | 2 % | 0.472 | 0.483 |
  | 10 % | 0.508 | 0.480 |
  | 20 % | 0.513 | 0.475 |
  | 50 % | 0.502 | 0.463 |

- **Results** (`results/alcohol_isoforest_{folds,summary}.csv`; tree 0.4172, boosted model on all wines 0.4177).
  Change in QWK over the tree, folds better / worse out of 15:

  | flagged | to_middle | step_in | step_out | second_choice | swap_gb | swap_gb_random | hybrid vs boosted |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 2 % | -0.0104 (0/15) | -0.0025 (3/12) | -0.0039 (1/14) | -0.0038 (1/14) | +0.0001 (7/7) | +0.0000 | -0.0003 +/- 0.003 |
  | 5 % | -0.0315 (0/15) | -0.0091 (0/15) | -0.0077 (0/15) | -0.0108 (0/15) | +0.0004 (8/6) | -0.0000 | -0.0001 +/- 0.003 |
  | 10 % | -0.0658 (0/15) | -0.0195 (0/15) | -0.0152 (0/15) | -0.0219 (0/15) | +0.0006 (9/6) | +0.0000 | +0.0001 +/- 0.002 |
  | 20 % | -0.1287 (0/15) | -0.0406 (0/15) | -0.0268 (0/15) | -0.0429 (0/15) | +0.0011 (10/5) | +0.0000 | +0.0006 +/- 0.003 |
  | 50 % | -0.2797 (0/15) | -0.0951 (0/15) | -0.0548 (0/15) | -0.1010 (0/15) | +0.0006 (9/6) | +0.0003 | +0.0001 +/- 0.001 |

  - **Anomalous is not the same as wrong.** The errors come from label noise among ordinary wines (E13, E16): the
    rare classes look like the middle classes, so an outlier detector has nothing to find. The AUC of 0.58 for
    2-class misses is the only trace of signal, and those wines are too few to move QWK.
  - **Every fixed fallback loses on almost every fold.** The tree's classes are already the QWK-best choice given
    alcohol, and the flag does not say in which direction a prediction is wrong, so moving it (toward the middle,
    away from it, or to the runner-up class) only adds error. The loss grows with q.
  - **Swapping to the boosted model gains a little more than a random swap** (up to +0.0011 vs +0.0000 at 20 %,
    paired difference +0.0011 +/- 0.0021). This makes sense: unusual chemistry is where the other ten features say
    something. But the gain is within noise, the best q was picked after seeing the results, and the hybrid is level
    with simply using the boosted model on every wine (+0.0006 +/- 0.0027, 8 / 7 folds). The gate adds a third
    component to explain and buys nothing.
- **Takeaway:** there is no learnable "this prediction is likely wrong" signal to gate on. This matches E42: the
  alcohol tree's confidence is its group accuracy, and nothing else separates right from wrong predictions. S5 is
  unchanged.

### E46: VotingRegressor and VotingClassifier (2026-12-15)
- **Question:** does an equal-weight vote of the alcohol-only glass boxes and the boosted / linear models beat its
  members? Does a vote of two glass boxes stay a glass box?
- **Setup:** `src/voting.py` (about 2 minutes). E38 protocol: 15 outer folds, cut points from 4-fold inner OOF
  scores, paired against the alcohol tree and against `lgbm_reg`.
  - **VotingRegressor** members: the depth-3 alcohol tree (E34), isotonic regression on alcohol (E38; bin 0.2, cap
    12.65), `lgbm_reg` (LGBM_BASE, 800 trees) and LinearSVR (epsilon 0.5, C 1, 11 standardised features; the best
    linear model of E44). The average of the members' predictions gets QWK cut points.
  - **VotingClassifier** members: a depth-3 alcohol tree classifier (min leaf 100), LightGBM multiclass (600 trees)
    and multinomial logistic regression on the 11 standardised features. Decisions: soft vote then expected class
    plus cut points (the repository's usual decision), soft vote then argmax, and hard (majority) vote.
  - One VotingRegressor and one VotingClassifier with all members are fitted per fit. The smaller votes average
    those fitted members, which is what an equal-weight Voting* of just those members returns; the script checks that
    the full average equals `VotingRegressor.predict` and `VotingClassifier.predict_proba`. `alcohol_search.Iso` is
    wrapped (`IsoReg`) so scikit-learn 1.9 tags it as a regressor; VotingRegressor rejects it otherwise.
- **Results** (`results/voting_{folds,summary}.csv`):

  | model | decision | QWK (15 folds) | vs tree | vs `lgbm_reg` | folds better / worse than `lgbm_reg` | class 8 per seed |
  |---|---|---:|---:|---:|---|---:|
  | alcohol tree | cut points | 0.4172 | | -0.0021 | 5 / 10 | 111 |
  | isotonic | cut points | 0.4189 | +0.0018 | -0.0003 | 7 / 8 | 218 |
  | `lgbm_reg` | cut points | 0.4193 | +0.0021 | | | 197 |
  | LinearSVR | cut points | 0.4126 | -0.0046 | -0.0067 | 1 / 14 | 0 |
  | vote tree + isotonic | cut points | 0.4180 | +0.0008 | -0.0013 | 7 / 8 | 248 |
  | vote tree + `lgbm_reg` | cut points | 0.4197 | +0.0026 | +0.0005 +/- 0.003 | 10 / 5 | 339 |
  | **vote isotonic + `lgbm_reg`** | cut points | **0.4209** | +0.0037 | **+0.0016 +/- 0.004** | 11 / 4 | 404 |
  | vote tree + isotonic + `lgbm_reg` | cut points | 0.4199 | +0.0028 | +0.0006 +/- 0.004 | 9 / 6 | 380 |
  | vote of all four regressors | cut points | 0.4191 | +0.0020 | -0.0002 | 7 / 8 | 293 |
  | any vote with LinearSVR, without `lgbm_reg` | cut points | 0.4165-0.4174 | -0.0007 to +0.0002 | -0.0028 to -0.0019 | 3-5 / 10-12 | 0-231 |
  | `lgbm_reg` + LinearSVR | cut points | 0.4161 | -0.0011 | -0.0032 | 1 / 14 | 55 |
  | tree classifier | cut points | 0.4170 | -0.0002 | -0.0023 | 3 / 12 | 150 |
  | LightGBM classifier | cut points | 0.4192 | +0.0020 | -0.0001 | 7 / 8 | 270 |
  | logistic regression | cut points | 0.4005 | -0.0167 | -0.0188 | 0 / 15 | 0 |
  | soft vote tree clf + LightGBM clf | cut points | 0.4190 | +0.0018 | -0.0003 | 7 / 8 | 235 |
  | soft vote, all three classifiers | cut points | 0.4173 | +0.0001 | -0.0020 | 4 / 11 | 99 |
  | soft vote, any members | argmax | 0.3651-0.3676 | -0.050 to -0.052 | -0.052 to -0.054 | 0 / 15 | 0 |
  | hard vote, any members | majority | 0.3490-0.3657 | -0.051 to -0.068 | -0.054 to -0.070 | 0 / 15 | 0 |

  - **The best vote is within noise of `lgbm_reg`.** Isotonic + `lgbm_reg` scores 0.4209, +0.0016 on 11 / 4 folds,
    but the paired SD is 0.0039 (standard error about 0.001 over 15 overlapping folds), and it is the best of 15
    votes, chosen after seeing the scores. It is the E06 result again: no combiner beats the best single model by
    more than the noise.
  - **The linear members hurt.** Every vote that includes LinearSVR or logistic regression scores below the same
    vote without them (for example `lgbm_reg` + LinearSVR 0.4161 vs `lgbm_reg` 0.4193). The linear model is smooth in
    alcohol, so averaging it in blurs the staircase that the cut points depend on.
  - **Votes predict more class 8** (339-404 per seed for the tree / isotonic + `lgbm_reg` votes, against 111-218 for
    the members). Averaging spreads the scores at the top, and the cut points place more wines above the 7|8 cut.
  - **Argmax and hard voting lose about 0.05** on every fold. With six imbalanced classes, majority and argmax
    follow the most frequent class and never predict class 8. The class must come from the expected class
    and QWK cut points (finding 2), so the decision rule matters far more than the vote.
  - **Explainability:** a vote of the alcohol tree and isotonic regression is still a glass box: the average of
    two step functions of alcohol is one step function (0.4180, between the two members). A vote with `lgbm_reg`
    stays explainable after the fact: SHAP values are additive, so the vote's attribution is half the exact TreeSHAP
    of `lgbm_reg` plus half the isotonic step for alcohol. Neither is simpler than the five-rule tree.
- **Takeaway:** equal-weight voting matches its best member within noise. Soft voting needs the expected class and
  cut points; argmax and hard voting lose 0.05. Isotonic + `lgbm_reg` (0.4209) is the only vote worth a second
  look, and it would need a public-LB check to beat S3, which is unlikely given the noise. S5 and S3 are unchanged.

### E47: StackingRegressor of isotonic regression and `lgbm_reg` (2026-12-15)
- **Question:** E46's best vote was the 50/50 average of isotonic regression on alcohol and `lgbm_reg` (0.4209). Does
  StackingRegressor, which learns the weights, do better?
- **Setup:** `src/stacking.py` (about 2.5 minutes). Members: isotonic regression on alcohol (E38; bin 0.2, cap 12.65)
  and `lgbm_reg` (LGBM_BASE, 800 trees). StackingRegressor fits them on 5 internal folds (`KFold(5, shuffle=True)`),
  fits a final estimator on those out-of-fold predictions, and refits the members on all rows. Two final
  estimators: `RidgeCV` (scikit-learn's default) and `LinearRegression(positive=True)` (non-negative weights).
  Each member alone and the 50/50 vote are scored from the same fitted members. E38 protocol: 15 outer folds, cut
  points from 4-fold inner OOF scores. QWK only sees the order of the score, so the intercept is irrelevant and a
  stack differs from the vote only through the ratio of its two weights.
- **Results** (`results/stacking_{folds,summary,weights}.csv`):

  | model | QWK (15 folds) | vs `lgbm_reg` | folds better / worse | vs 50/50 vote | folds better / worse | class 8 per seed |
  |---|---:|---:|---|---:|---|---:|
  | isotonic | 0.4189 | -0.0003 | 7 / 8 | -0.0020 | 3 / 12 | 218 |
  | `lgbm_reg` | 0.4193 | | | -0.0016 | 4 / 11 | 197 |
  | 50/50 vote (E46) | 0.4209 | +0.0016 +/- 0.004 | 11 / 4 | | | 404 |
  | stack, RidgeCV | 0.4200 | +0.0008 +/- 0.005 | 9 / 6 | -0.0009 +/- 0.003 | 6 / 9 | 350 |
  | stack, non-negative LS | 0.4190 | -0.0003 +/- 0.003 | 8 / 7 | -0.0019 +/- 0.003 | 7 / 8 | 275 |

  Learned weights (mean +/- SD over the 15 outer training sets; on all of train in brackets):

  | final estimator | isotonic | `lgbm_reg` | isotonic share |
  |---|---:|---:|---:|
  | RidgeCV | 0.49 +/- 0.06 (0.45) | 0.51 +/- 0.06 (0.55) | 0.49 (0.45) |
  | non-negative LS | 0.49 +/- 0.07 (0.44) | 0.52 +/- 0.08 (0.57) | 0.49 (0.44) |

  - **The stack learns the vote.** Both final estimators put about half the weight on each member, and the weights
    sum to about 1. On all of train they lean slightly to `lgbm_reg` (0.55-0.57), the better regressor of the two.
  - **Yet it scores 0.001-0.002 below the vote.** The stack and the vote are almost the same model, but their
    QWKs differ by as much as the vote's own lead over `lgbm_reg`. The differences come from where the cut points
    land, as the weight ratio moves by +/-0.06-0.07 from fold to fold. So the vote's 0.4209 is partly luck, and its
    +0.0016 over `lgbm_reg` is a noise-level result (as E46 said).
  - **Learned weights add variance, not skill.** With two members of almost equal strength, the best weight is
    near 0.5 and estimating it costs more than it gains. Non-negative LS, whose weights vary most, scores lowest.
  - **Explainability:** a stack is a weighted vote here, so it explains the same way as E46's vote: the weight on
    isotonic times its alcohol step, plus the `lgbm_reg` weight times its exact TreeSHAP.
- **Takeaway:** stacking isotonic + `lgbm_reg` scores 0.4190-0.4200, level with `lgbm_reg` and below the 50/50
  vote. Neither the stack nor the vote is a reliable gain over S3, and neither is simpler. S5 and S3 are unchanged.

### E48: class-conditional IsolationForest on the chemistry without alcohol (2026-12-15)
- **Question:** E45's IsolationForest saw all classes and all 11 features, so it could only ask "is this wine
  unusual?". If each forest sees one class and only the chemistry the alcohol tree does not use, it asks "does this
  wine's chemistry look like the class it was predicted as?". Does that find the wrong predictions?
- **Setup:** `src/class_isoforest.py` (about 45 s). Six IsolationForests (300 trees each), one per quality class, each
  fitted on that class's training wines (about 70 for class 3, 160 for class 8, 5,000 for class 5) and the 10 features
  without alcohol. A held-out wine is scored by the forest of the class the alcohol tree predicts for it. Each score
  is turned into a percentile against the forest's own training wines, which puts the six forests on one scale.
  Detectors compared:
  - `pooled_all`: one forest, all classes, all 11 features (= E45);
  - `pooled_noalc`: one forest, all classes, without alcohol (the effect of dropping alcohol alone);
  - `class_noalc`: the forest of the predicted class, without alcohol (the E48 idea).

  Fallbacks for the flagged q %: the E45 set, plus `best_fit`, the class among (predicted - 1, predicted,
  predicted + 1) whose forest finds the wine least anomalous. Base model: the alcohol tree (S5); E38 protocol, 15 folds.
- **Detector quality** (`results/class_isoforest_{folds,summary}.csv`):

  | detector | AUC: prediction wrong | AUC: off by 2+ | AUC: true class 3, 4 or 8 | error rate, top 10 % / rest |
  |---|---:|---:|---:|---|
  | pooled, all features (E45) | 0.526 | 0.576 | 0.523 | 0.508 / 0.480 |
  | pooled, without alcohol | 0.505 | 0.524 | 0.514 | 0.477 / 0.483 |
  | per predicted class, without alcohol | 0.506 | 0.522 | 0.511 | 0.482 / 0.483 |

- **Change in QWK over the tree** (folds better / worse out of 15), class-conditional detector:

  | flagged | to_middle | step_in | step_out | second_choice | best_fit | swap_gb | swap_gb_random |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 2 % | -0.0042 (2/13) | -0.0007 (5/10) | -0.0050 (0/15) | -0.0038 (1/14) | -0.0052 (1/14) | +0.0003 (8/6) | +0.0001 |
  | 5 % | -0.0134 (0/15) | -0.0039 (1/14) | -0.0096 (0/15) | -0.0117 (0/15) | -0.0129 (0/15) | +0.0006 (10/5) | +0.0000 |
  | 10 % | -0.0311 (0/15) | -0.0098 (0/15) | -0.0174 (0/15) | -0.0224 (0/15) | -0.0226 (0/15) | +0.0005 (11/4) | +0.0001 |
  | 20 % | -0.0705 (0/15) | -0.0257 (0/15) | -0.0288 (0/15) | -0.0461 (0/15) | -0.0355 (0/15) | +0.0002 (9/6) | +0.0002 |
  | 30 % | -0.1137 (0/15) | -0.0423 (0/15) | -0.0378 (0/15) | -0.0672 (0/15) | -0.0486 (0/15) | +0.0003 (9/6) | +0.0000 |

  - **Without alcohol the detector is at chance.** AUC 0.505-0.506 for "prediction wrong", pooled or per class. The
    chemistry the tree does not use says nothing about whether its prediction is right, which is finding 12 again:
    the other ten features add about 0.003 QWK at most.
  - **E45's weak signal was alcohol.** Dropping alcohol from the pooled forest takes the AUC from 0.526 to 0.505 and
    the AUC for 2-class misses from 0.576 to 0.524. E45's forest was flagging wines with unusual alcohol, which the
    tree already sees.
  - **Conditioning on the class adds nothing** (0.506 vs 0.505). The classes overlap almost completely in chemistry
    (E16), so a class 5 wine looks as normal to the class-6 forest as to its own. `best_fit` shows this: it moves
    73-80 % of the flagged wines to a neighbouring class, and loses QWK on 14-15 of 15 folds at every rate.
  - **The swap to the boosted model is at noise level** (+0.0002 to +0.0006, against +0.0000 to +0.0002 for
    random wines; paired difference +0.0000 to +0.0005, SD 0.001), smaller than with E45's all-feature forest.
- **Takeaway:** a per-class IsolationForest on the chemistry without alcohol cannot tell right from wrong
  predictions (AUC 0.506). The only signal in E45 came from alcohol, which the tree already uses. Every fixed
  fallback, including moving a wine to the class its chemistry fits best, loses QWK. S5 is unchanged.

### E49: the reverse of E48, predict from the chemistry and flag with alcohol (2026-12-15)
- **Question:** E48 gated the alcohol tree with the chemistry and found nothing. Turn it around: predict from the
  chemistry without alcohol, and use alcohol to flag the predictions that are likely wrong. The detector now holds
  the strong signal, so does the gate work, and can the hybrid beat the alcohol tree?
- **Setup:** `src/alcohol_gate.py` (about 1 minute). Base model: LightGBM regression (LGBM_BASE, 800 trees) on the 10
  features without alcohol, with QWK cut points. Detectors on alcohol, each score a percentile against the forest's own
  training wines:
  - `pooled_alc`: one IsolationForest on alcohol over all classes (flags unusually low or high alcohol);
  - `class_alc`: one IsolationForest on alcohol per quality class, scoring each wine with the forest of its
    predicted class ("is this alcohol typical for the predicted class?").

  Fallbacks for the flagged q % (2-90 %): the E45 set on the chemistry model's score, `best_fit` (the neighbouring or
  same class whose alcohol forest finds the wine most normal), `swap_tree` (the alcohol tree's prediction) and a
  random-swap control. References: the chemistry model 0.1424, the alcohol tree 0.4172, `lgbm_reg` 0.4193. E38
  protocol, 15 folds.
- **Results** (`results/alcohol_gate_{folds,summary}.csv`):

  | detector | AUC: prediction wrong | AUC: off by 2+ | error rate, top 10 % / rest |
  |---|---:|---:|---|
  | pooled, alcohol | 0.520 | 0.524 | 0.670 / 0.625 |
  | per predicted class, alcohol | 0.563 | 0.624 | 0.774 / 0.614 |

  QWK of the hybrid (chemistry model with the flagged wines replaced), per-class detector:

  | flagged | best_fit | swap_tree | random swap to tree | swap_tree vs alcohol tree | folds better / worse |
  |---:|---:|---:|---:|---:|---|
  | 2 % | 0.1476 | 0.1723 | 0.1477 | -0.245 | 0 / 15 |
  | 10 % | 0.1891 | 0.2396 | 0.1697 | -0.178 | 0 / 15 |
  | 20 % | 0.2140 | 0.2909 | 0.1956 | -0.126 | 0 / 15 |
  | 50 % | 0.2375 | 0.3467 | 0.2773 | -0.071 | 0 / 15 |
  | 90 % | 0.2184 | 0.3955 | 0.3921 | -0.022 | 0 / 15 |

  - **This time the gate works.** The per-class alcohol forest flags wines that are wrong 77-82 % of the time at the
    top 2-10 %, against 61-63 % for the rest (AUC 0.56, 0.62 for 2-class misses). Swapping the flagged wines to the
    alcohol tree beats swapping random wines by up to +0.095 QWK (at 20 %, SD 0.008). The per-class forest is much
    better than the pooled one (AUC 0.520), because "alcohol atypical for this class" is the chemistry model's real
    mistake, not "alcohol unusual".
  - **The hybrid never reaches the alcohol tree.** At every flag rate it is below the tree on 15 / 15 folds, and it
    climbs toward the tree as q grows (0.17 at 2 %, 0.40 at 90 %). The pooled detector at 90 % flags every wine
    (the alcohol percentiles tie), and there it equals the tree exactly. The best rate is "swap everything".
  - **`best_fit` peaks at 0.24.** Picking the class whose alcohol forest fits best is a crude alcohol classifier, far
    below the alcohol tree, which uses alcohol directly.
  - **Unlike E45 and E48, some fixed fallbacks gain here.** With the per-class detector, to-middle and step-in reach
    0.21 at 20-30 % flagged (+0.07 over the chemistry model) and second-choice 0.16; step-out loses. The flagged
    wines really are wrong, and a 0.14 model is close to guessing, so almost any change helps. All stay far below the
    alcohol tree.
- **Takeaway:** when the detector has the strong feature, it finds the errors, and the best fix is to hand every
  wine to a model of that feature. The gate is a weak version of the alcohol tree: it can only move the hybrid toward
  the tree, never past it. Together with E45 and E48, this shows the chemistry and alcohol do not split into "who
  predicts" and "who checks". Alcohol does the work, and the other ten features add nothing in either role. S5 is
  unchanged.

### E50: re-predict the alcohol tree's confused zones from the chemistry without alcohol (2026-12-15)
- **Question:** the E34 tree gives every wine in a leaf one class, so each leaf's class mix is its error
  (`results/alcohol_tree_leaves.csv`). Three alcohol zones carry most of it: under 9.975 % (predicted 5, 35 % are
  6), 10.95-11.95 % (predicted 7, 46 % are 6) and 11.95-12.65 % (predicted 8, 55 % are 7, 4 % are 8). Inside a zone
  alcohol is used up. Can the other ten features sort the wines of a zone?
- **Setup:** `src/alcohol_zone_chem.py` (about 1 minute). The E34 leaves are merged into five zones: `z56` (< 9.975),
  `z10` (9.975-10.95), `z67` (10.95-11.95), `z78` (11.95-12.65), `zhigh` (>= 12.65). Each zone gets its own
  LightGBM regression (LGBM_BASE, 800 trees) on the 10 features without alcohol, trained only on that zone's training
  wines. Its score replaces the tree's leaf mean for the zone, and the QWK cut points are refitted per variant on
  inner OOF scores. Variants: each zone alone, `confused` (z56 + z67 + z78) and `all`. Controls: the zone's
  training mean (`_const`), and the zone model's scores permuted among the zone's wines (`z78_shuffled`: same spread,
  no link to the wine). E38 protocol, 15 folds. The zone boundaries come from the E34 tree on all of train (alcohol
  cut points only).
- **Results** (`results/alcohol_zone_chem_{folds,zones,summary}.csv`):

  | variant | QWK (15 folds) | vs alcohol tree | folds better / worse |
  |---|---:|---:|---|
  | alcohol tree | 0.4172 +/- 0.010 | | |
  | z56 (5 vs 6) | 0.4164 | -0.0008 +/- 0.001 | 2 / 11 |
  | z10 | 0.4168 | -0.0004 +/- 0.003 | 6 / 9 |
  | z67 (6 vs 7) | 0.4167 | -0.0004 +/- 0.002 | 8 / 7 |
  | z78 (7 vs 8) | 0.4204 | +0.0032 +/- 0.002 | 13 / 2 |
  | z78, scores shuffled | 0.4194 | +0.0022 +/- 0.003 | 10 / 4 |
  | z78, constant | 0.4172 | 0 | 0 / 0 |
  | confused (z56 + z67 + z78) | 0.4182 | +0.0010 +/- 0.004 | 9 / 6 |
  | all five zones | 0.4091 | -0.0081 +/- 0.005 | 1 / 14 |
  | `lgbm_reg` (11 features) | 0.4193 | +0.0021 +/- 0.003 | 10 / 5 |
  | chemistry only, no zones | 0.1424 | -0.275 | 0 / 15 |

  Inside each zone, on the held-out wines (means over 15 folds):

  | zone | wines / fold | accuracy, tree / zone model | Spearman, zone score vs quality | AUC, confused pair |
  |---|---:|---|---:|---:|
  | z56 | 1,622 | 0.587 / 0.587 | 0.058 | 0.533 (6 vs 5) |
  | z10 | 729 | 0.507 / 0.500 | -0.004 | 0.489 (6 vs 5) |
  | z67 | 500 | 0.332 / 0.340 | 0.055 | 0.547 (7 vs 6) |
  | z78 | 111 | 0.449 / 0.260 | 0.120 | 0.473 (8 vs 7) |
  | zhigh | 38 | 0.433 / 0.433 | (constant) | 0.500 |

  - **The chemistry cannot sort the confused wines.** In the two big confusion zones the zone model separates the
    confused classes at AUC 0.53 (5/6 under 10 %) and 0.55 (6/7 at 11-12 %), and its Spearman with quality is about
    0.06. Accuracy inside the zone does not move. Re-predicting the z56 zone loses on 11 of 15 folds.
  - **The z78 gain is not chemistry.** z78 is the only variant that gains (+0.0032, 13/15 folds), but its AUC for 8 vs
    7 is 0.47, below chance, and its accuracy in the zone drops from 0.45 to 0.26. The same scores shuffled among the
    zone's wines keep +0.0022 of the gain. The gain comes from spreading one leaf's wines over the 7/8 cut point
    (a hedge between "all 7" and "all 8", which QWK rewards), not from picking the right wines. The remaining
    +0.001 is within noise. The zone holds about 445 training wines, of which about 20 are class 8.
  - **Re-predicting every zone costs 0.008** (14/15 folds worse): the extra noise in the zone scores blurs the steps
    between zones.
- **Takeaway:** the confusion the alcohol tree leaves is not something the other ten features can resolve. Inside a
  fixed alcohol band, the chemistry carries almost no information about quality. This agrees with E14, E28 and E49
  from a different angle: here the chemistry gets each zone's wines to itself and still finds nothing.
  `submissions/alcohol_zone_chem_z78.csv` was written (`--submit`) but is not a candidate, because its gain is the
  shuffle control's. S5 is unchanged.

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

## 5. Key findings so far

1. **The noise ceiling is low.** Every reasonable model or ensemble scores 0.417-0.4215 in nested CV.
2. **Tuning the cut points decides QWK.** The same probabilities score 0.365 with argmax and 0.417 with
   expected class plus tuned cut points.
3. **Regularisation matters more than the choice of method.** Shallow LightGBM gains about 0.01, and forests
   need `min_samples_leaf` of about 20-40.
4. **The paper's conclusions hold here.** The CLM is the weakest model on wine, OSOA does not beat naive OF,
   and the Tutz joint ensemble is pulled down by its CLM member.
5. **The data differs from the original.** Alcohol is the only strong signal (Spearman 0.39, about 68% of
   SHAP importance). In the UCI data volatile acidity correlates strongly with quality; here its
   correlation is about 0.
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
21. **The competition is a shifted synthetic dataset** (E22). Its class proportions match UCI red wine closely,
    but it has narrower feature distributions and much weaker volatile-acidity, sulphates and citric-acid links
    with quality; no exact UCI feature rows are reused.
22. **Router-specific thresholds do not help** (E23). A shared regression score with E19/E20 group routing scores
    0.3752 / 0.3692, far below the same score with global thresholds (0.4193), and wins on no seed or outer fold.
23. **A class-5/6 specialist gives only a small gain** (E24). It adds +0.00132 QWK to the six-class classifier,
    but changes 5/6 recall by less than half a percentage point and still never predicts classes 3, 4 or 8.
24. **Class 5 is detectable but overlaps with other classes** (E25). The binary model has 73.7% class-5 recall
    and 59.0% precision at a 0.5 cutoff; it incorrectly labels 44.8% of class 6 and 49.2% of class 4 as class 5.
25. **A single interpretable tree trades QWK for interpretability** (E26). It scores 0.4057 QWK versus 0.4178 for
    LightGBM on paired nested-CV folds and wins 1 of 5. Its larger fold SD comes almost entirely from one bad fold
    (0.361 vs 0.409); on the other four folds it is within 0.008 of LightGBM.
26. **FACE confirms the alcohol staircase exactly on a neural network** (E27). A 64-64 MLP scores 0.4146 (0.007
    below `lgbm_reg`); FACE decomposes each prediction exactly and shows alcohol's contribution stepping at 10, 11
    and 12%, with the other ten features moving any prediction by about 0.03. The repository's 30-20-5 network
    scores only 0.3842 and dies on some seeds.
27. **Without alcohol a neural network scores 0.12** (E28), below LightGBM without alcohol (0.15). FACE shows it
    rebuilding alcohol from total sulfur dioxide (26% of attribution, 3.4 times its E27 weight); its score still
    has a rank correlation of 0.24 with alcohol, which it never sees.
28. **Constraining the MLP away from alcohol costs QWK** (E29). Alcohol dropout and a residual design keep the score
    (within 0.002 of E27). An attribution penalty and a capped alcohol branch cut alcohol's share to 22% and 9%,
    but lose 0.054 and 0.013 QWK, and the weight moves to the SO2 proxies.
29. **A damped chemistry correction is the best MLP** (E30). f(alcohol) + lambda x g(other ten), with lambda chosen
    by nested CV (about 0.7), scores 0.4193, 0.002 below `lgbm_reg`. The correction changes the class of 1% of wines,
    and the full correction (lambda = 1) overfits (0.4131).
30. **The correction's feature ranking is noise** (E31). Across 15 networks it is less stable than for networks
    trained on shuffled residuals, and attributions are only 1.03-1.26x the null. Only four directions are
    consistent: fixed acidity and free SO2 up, citric acid and total SO2 down.
31. **A residual LightGBM does not beat the joint model** (E32). Alcohol-only LightGBM + a damped correction scores
    0.4174-0.4178, below `lgbm_reg` on 5/5 folds. Allowing interactions in the correction adds 0.0004.
32. **Splitting LightGBM into alcohol-only and no-alcohol models does not help** (E33). The NNLS blend of the four
    models (regressor and classifier, each fitted twice) scores 0.4164, below `lgbm_reg` on 5/5 folds. It keeps the
    alcohol-only classifier and a small no-alcohol correction. Its exact SHAP gives alcohol 81% of the importance.
33. **A tree on alcohol alone ties LightGBM** (E34). Depth 3 and 8 leaves give 0.4183, against 0.4178 for
    `lgbm_reg` on the same folds and 0.4057 for the E26 tree on all features (worse on 5/5 folds). Deeper trees only
    fit noise. The figure `figures/alcohol_quality.png` shows why: mean quality is flat within each whole-number
    band and jumps between them.
34. **Shape doesn't matter for alcohol** (E35, E36). A straight line (0.4164; +0.36 quality per % alcohol),
    polynomials (0.4152-0.4171) and isotonic regression (0.4168, identical to the tree on every fold) all land at
    0.416-0.417. With one feature, the QWK cut points at 10% and 11% decide everything. That is the alcohol-only
    ceiling, 0.004-0.005 below the best model.
35. **Stacking one tree per feature under a final tree adds nothing** (E37). The final tree spends 99% of its error
    reduction on the alcohol score; its only class-changing split on another feature is pH, which decides 7 vs 8 at
    12-12.65% alcohol. It scores 0.4174, +0.0006 over the alcohol tree and below `lgbm_reg` on 5/5 folds.
36. **The five-rule alcohol tree is the best setting found** (E38). Among 104 tree settings, depth 3 ties for best
    (0.4172 over 15 folds). Isotonic regression gains only when it may drop above 12.65% (nested 0.4208, +0.0037 on
    12/15 folds, about +0.002 after allowing for luck). The tree and isotonic settings chosen on all of train both
    reproduce S5 exactly.
37. **Total SO2 is linear but weak, and pH is flat** (E40). Only alcohol has a staircase. Total SO2 is flat to
    45 mg/L and then slopes down; a straight line fits it as well as isotonic regression (out-of-fold R^2 0.011, against
    0.179 for alcohol), and most of that slope is shared with alcohol. Adding it to the alcohol model changes QWK by
    -0.0009 as a regression input and -0.0003 as a blend with a learned weight (w = 0.98 on alcohol); both are
    better on only 4/15 folds. pH has no trend (R^2 0.000).
38. **The loss does not matter for the alcohol models; the cut points do** (E41). CORAL, log-loss and Brier trees
    pick the same splits as the MSE tree (within 0.0002 QWK). Per-threshold isotonic fits (CORAL = calibrated
    probabilities) lose 0.0009. QWK-cost losses that predict integer classes or medians lose 0.05-0.12, because
    they leave the cut points too few score levels. The other losses only raise the no-cut-point QWK from 0.345 to
    0.365.
39. **Confidence-Aware Learning adds nothing to the alcohol models** (E42). CE + Correctness Ranking Loss changes
    QWK by at most +/-0.0007 for the leaf-logit tree and the monotone cumulative-logit model. A piecewise-constant
    model trained on CE already sets each group's confidence to that group's accuracy, so CRL has no ranking left to
    correct.
40. **An IsolationForest cannot find the wrong predictions** (E45). Its anomaly score has AUC 0.53 for "the alcohol
    tree is wrong". Replacing the flagged wines' predictions with a safer, runner-up or shifted class loses QWK on
    almost every fold; swapping them to an 11-feature boosted model is level with using that model everywhere.
41. **Voting does not beat its best member** (E46). The best equal-weight VotingRegressor (isotonic on alcohol +
    `lgbm_reg`, 0.4209) is +0.0016 +/- 0.004 over `lgbm_reg`, chosen from 15 votes. Linear members pull every vote
    down. Soft argmax and hard majority voting lose about 0.05; they never predict class 8.
42. **Stacking learns the 50/50 vote and scores lower** (E47). A StackingRegressor of isotonic + `lgbm_reg` puts
    about 0.49 / 0.51 weight on the two, yet scores 0.4190-0.4200 against 0.4209 for the plain vote. Cut-point noise
    of 0.001-0.002 is as large as any gain from combining the two models.
43. **A per-class IsolationForest on the chemistry without alcohol is at chance** (E48). One forest per quality class,
    scoring each wine against its predicted class, gives AUC 0.506 for "the alcohol tree is wrong". E45's 0.526 came
    from alcohol. Moving flagged wines to the neighbouring class their chemistry fits best loses QWK on 14-15 of 15 folds.
44. **The reverse gate finds errors but cannot beat alcohol alone** (E49). With a chemistry-only model (0.14) and one
    alcohol IsolationForest per class as the gate, flagged wines are wrong 77-82 % of the time and swapping them to
    the alcohol tree beats random swaps by up to +0.095. But the hybrid is below the alcohol tree on 15 / 15 folds at
    every flag rate: the best gate is to swap every wine.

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
- [x] Compare original UCI red-wine data with competition data (E22); the files are not combined.
- [ ] Check whether course rules allow adding the original UCI data to training; E22 was comparison only.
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
