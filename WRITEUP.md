# HW3 Experiment Log: Wine Quality (QWK)

Competition: `nycu-big-data-2026-fall-assignment-3`. It closes **2026-12-22 15:55 UTC** and is graded on QWK
and on explainability. The README covers how to run the code. This file records what was tried and what came
of it. Add new experiments at the bottom of section 4 and new rows to the submission log.

## 1. Status at a glance

| | |
|---|---|
| Best nested-CV QWK | 0.4215: LightGBM regression (`single:lgbm_reg`), tied with `single:lgbm_sp` |
| Best public LB | 0.4446: `ens_nnls.csv` (linear stacking ensemble) |
| Planned final picks | `ens_single_lgbm_reg.csv` (primary, explainable with TreeSHAP) + `ens_nnls.csv` (hedge) |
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
(0.4173), and the E01 baselines `lgbm.csv` and `ridge.csv`.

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

## 5. Key findings so far

1. **The noise ceiling is low.** Every reasonable model or ensemble scores 0.417-0.4215 in nested CV.
2. **Tuning the cut points decides QWK.** The same probabilities score 0.365 with argmax and 0.417 with
   expected class plus tuned cut points.
3. **Regularisation matters more than the choice of method.** Shallow LightGBM gains about 0.01, and forests
   need `min_samples_leaf` of about 20-40.
4. **The paper's conclusions hold here.** The CLM is the weakest model on wine, OSOA does not beat naive OF,
   and the Tutz joint ensemble is pulled down by its CLM member.
5. **The data differs from the original.** Alcohol is the only strong signal (Spearman 0.39). In the UCI data
   volatile acidity correlates strongly with quality; here its correlation is about 0.

## 6. Next experiments / TODO

- [ ] **Explainability (half the grade):** global SHAP (beeswarm and dependence) and local SHAP (waterfall for a
      few wines) for `lgbm_reg`, plus EBM shape functions as an interpretable-by-design comparison.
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
