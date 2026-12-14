# HW3 Experiment Log: Wine Quality (QWK)

Competition: `nycu-big-data-2026-fall-assignment-3`. It closes **2026-12-22 15:55 UTC** and is graded on QWK
and on explainability. The README covers how to run the code. This file records what was tried and what came
of it. Add new experiments at the bottom of section 4 and new rows to the submission log.

## 1. Status at a glance

| | |
|---|---|
| Best nested-CV QWK | 0.4215: LightGBM regression (`single:lgbm_reg`), tied with `single:lgbm_sp`. CatBoost scores 0.4200 (E08). |
| Best interpretable-by-design model | 0.4168: proportional-odds CLM + alcohol steps (`clm_steps`, E11-E12), 14 coefficients. It is 0.0047 +/- 0.0029 below `lgbm_reg` (behind on 5/5 folds). |
| Best public LB | 0.4446: `ens_nnls.csv` (linear stacking ensemble) |
| Planned final picks | `ens_single_lgbm_reg.csv` (primary, explainable with TreeSHAP) + `ens_nnls.csv` (hedge). Glass-box option: `ens_single_clm_steps_alcohol.csv` (not yet submitted). |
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
| S2 | 2026-11-30 | `ens_nnls.csv` | NNLS stacking over 9 base models (E06) | 0.4207 +/- 0.009 | **0.4446** | weights: lgbm_clf .139, lgbm_reg .135, rf_clf .038, ebm .034 (on z-scored scores) |
| S3 | 2026-11-30 | `ens_single_lgbm_reg.csv` | LightGBM regression, regularised (E06) | **0.4215** +/- 0.009 | 0.4409 | primary final candidate |

Generated but not submitted: `ens_single_lgbm_sp.csv` (0.4215), `ens_hill.csv` (0.4208), `ens_tutz.csv`
(0.4173), and the E01 baselines `lgbm.csv` and `ridge.csv`. E08 added `ens_single_cat_reg.csv` (0.4200),
`ens_avg_with_cat.csv` (0.4210) and `ens_nnls_with_cat.csv` (0.4186). The last one predicts only 29 wines as
class 8, so its cut points look unstable; do not submit it.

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
- **Submission:** `ens_single_ontram_hybrid_steps_alcohol.csv` (not submitted).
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

## 6. Next experiments / TODO

- [x] SHAP explanations (global, dependence, local) for `lgbm_reg` and `cat_reg` (E08, `src/explain_shap.py`).
- [x] EBM shape functions as an interpretable-by-design comparison with the SHAP plots (E10, `src/explain_ebm.py`).
- [x] Alcohol step indicators / `floor(alcohol)` for the CLM, EBM and ontram GAM (E11). Large gain for the CLM,
      none for EBM.
- [x] ontram hybrid: a shape network for alcohol with linear terms for the rest (E12).
- [ ] A less restrictive intercept, e.g. cut points that depend on alcohol band only (non-proportional odds for
      alcohol). E09 found evidence against proportional odds; check whether it is all in alcohol.
- [ ] Decide whether to submit `ens_single_clm_steps_alcohol.csv` as a glass-box final pick (it predicts no
      class 8; see E11).
- [ ] **Original UCI red-wine data** (1,599 rows) added to training. First check that the course allows outside
      data. This is the most likely lever to move scores by more than noise.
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
