"""Standardize every feature (z-score); plot the mean z-score per quality label (one line per feature)."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df = pd.read_csv('data/train.csv').drop(columns='id')
X = df.drop(columns='quality'); X = (X - X.mean()) / X.std()
g = X.groupby(df['quality']).mean()
ax = g.plot(marker='o', figsize=(11, 6), colormap='tab20')
ax.axhline(0, color='gray', lw=0.8); ax.set(xlabel='quality label', ylabel='mean standardized value (z-score)', title='Standardized features, mean per quality label')
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left'); plt.tight_layout(); plt.savefig('figures/feature_by_label_zscore.png', dpi=130)
print(g.round(3).to_string())
