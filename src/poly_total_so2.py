"""Polynomial regression: quality ~ poly(standardized total sulfur dioxide). CV picks the degree; plots fit vs per-label means."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score
df = pd.read_csv('data/train.csv'); col = 'total sulfur dioxide'
x = ((df[col] - df[col].mean()) / df[col].std()).to_numpy()[:, None]; y = df['quality'].to_numpy()
cv = KFold(5, shuffle=True, random_state=2026); res = {}
for d in range(1, 7):
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), LinearRegression())
    r2 = cross_val_score(m, x, y, cv=cv, scoring='r2'); rm = -cross_val_score(m, x, y, cv=cv, scoring='neg_root_mean_squared_error')
    res[d] = m; print(f'degree {d}: CV R2 {r2.mean():.4f}  RMSE {rm.mean():.4f}')
fig, ax = plt.subplots(figsize=(9, 5.5)); g = np.linspace(x.min(), x.max(), 300)[:, None]
ax.scatter(x, y + np.random.default_rng(0).uniform(-.15, .15, len(y)), s=2, alpha=.15, color='gray', label='wines (y jittered)')
for d in (1, 2, 3):
    ax.plot(g, res[d].fit(x, y).predict(g), lw=2, label=f'degree {d}')
ax.set(xlabel='standardized total sulfur dioxide (z)', ylabel='quality', title='Polynomial regression: quality ~ total SO2 (z)'); ax.legend()
plt.tight_layout(); plt.savefig('figures/poly_total_so2.png', dpi=130)
