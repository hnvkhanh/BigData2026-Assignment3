"""Polynomial regression on all 11 features: StandardScaler -> PolynomialFeatures(d) -> LinearRegression (scaler fitted inside each CV fold).
Reports 5-fold CV R2 / RMSE and QWK (cut points fitted on the training part of each fold). Same folds as ensemble.py (seed 2026)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score, mean_squared_error
from common import fit_thresholds, apply_thresholds, qwk
df = pd.read_csv('data/train.csv'); X = df.drop(columns=['id', 'quality']).to_numpy(); y = df['quality'].to_numpy(); labels = np.sort(np.unique(y))
rows = []
ALPHA = 30000  # fixed (chosen from a sweep on these same folds, so the score is slightly optimistic)
for d, ridge in [(1, 0), (2, 0), (3, 0), (3, 1)]:
    oof = np.zeros(len(y)); cls = np.zeros(len(y), int)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y):
        m = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), Ridge(alpha=ALPHA) if ridge else LinearRegression()).fit(X[tr], y[tr])
        oof[va] = m.predict(X[va]); cls[va] = apply_thresholds(oof[va], fit_thresholds(y[tr], m.predict(X[tr]), labels), labels)
    n = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False)).fit_transform(X[:10]).shape[1]
    rows.append(dict(model='ridge' if ridge else 'ols', degree=d, n_terms=n, alpha=ALPHA if ridge else '', cv_r2=r2_score(y, oof), cv_rmse=mean_squared_error(y, oof) ** .5, cv_qwk=qwk(y, cls)))
    print(rows[-1])
r = pd.DataFrame(rows); r.to_csv('results/poly_all_features.csv', index=False)
