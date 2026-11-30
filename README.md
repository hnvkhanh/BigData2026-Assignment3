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
  but here its correlation is about 0.

## Layout

```
src/common.py       load_data, qwk, threshold fitting (regression -> classes), stratified folds, write_submission
src/train.py        single-model 5-fold CV baseline: --model {lgbm, ebm, ridge}
src/base_models.py  9 base learners -> oof/<name>.npz (OOF + test predictions)
src/ensemble.py     combiners over oof/, scored by nested CV -> results/ensemble_cv.csv, submissions/ens_*.csv
data/               competition files (gitignored)
oof/                cached base-model predictions (gitignored)
submissions/        generated CSVs (gitignored)
```

## Ensemble (following Buczak, Horn & Pauly, 2025)

```bash
.venv/Scripts/python src/base_models.py           # ~2 min on 28 cores; cached models are skipped (--force to redo)
.venv/Scripts/python src/ensemble.py --write nnls hill tutz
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

Combiners: `tutz` is the joint ensemble of Tutz (2021) from the paper: a performance-weighted mean of class
probabilities, then expected class and thresholds. The others are `avg` (z-score mean), `nnls` (non-negative
linear stacking), `hill` (Caruana greedy selection) and `stack_lr` (logistic stacking on probabilities).

The combiners are scored by **nested CV**: weights and thresholds are fitted on 4/5 of the OOF rows and scored on
the other 1/5.

**Results, the submission log and the experiment history are in [WRITEUP.md](WRITEUP.md).**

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
- Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). Ensemble selection from libraries of models.
  In *Proceedings of the 21st International Conference on Machine Learning (ICML)*.
  https://doi.org/10.1145/1015330.1015432 (`hill`)

Data:

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine quality. UCI Machine Learning
  Repository. https://doi.org/10.24432/C56S3T (CC BY 4.0). The competition data is a synthetic version generated
  from it; see also https://www.kaggle.com/datasets/yasserh/wine-quality-dataset
