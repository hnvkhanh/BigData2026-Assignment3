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
