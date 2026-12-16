"""Does polynomial regression make the same mistakes as lgbm_reg / dtree_all?  Same protocol as mlp_vs_trees.py: held-out classes from
cut points fitted on 4/5 of each model's OOF scores, applied to the other 1/5 (StratifiedKFold seed 2026). Poly OOF scores come from
StandardScaler -> PolynomialFeatures -> OLS (deg 1) / Ridge alpha 30000 (deg 3), 5-fold seed 2026.  Prints only."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from common import load_data, fit_thresholds, apply_thresholds, qwk
tr_df = load_data()[0]; y = tr_df['quality'].to_numpy(); alc = tr_df['alcohol'].to_numpy(); X = tr_df.drop(columns=['id', 'quality']).to_numpy()
labels = np.sort(np.unique(y)); skf = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
S = {}
for name, d, reg in [('poly1_ols', 1, LinearRegression()), ('poly3_ridge', 3, Ridge(alpha=30000))]:
    s = np.zeros(len(y))
    for tr, va in skf: s[va] = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), reg).fit(X[tr], y[tr]).predict(X[va])
    S[name] = s
for m in ['lgbm_reg', 'dtree_all']: S[m] = np.load(f'oof/{m}.npz')['oof_score']
C = {}
for m, s in S.items():
    c = np.zeros(len(y), int)
    for tr, va in skf: c[va] = apply_thresholds(s[va], fit_thresholds(y[tr], s[tr], labels), labels)
    C[m] = c
print('QWK / accuracy / MAE:'); [print(f'  {m:12s} {qwk(y, c):.4f}  {np.mean(c==y):.3f}  {np.mean(abs(c-y)):.3f}') for m, c in C.items()]
for p in ['poly1_ols', 'poly3_ridge']:
    print(f'\n== {p}')
    for t in ['lgbm_reg', 'dtree_all']:
        wa, wb = C[p] != y, C[t] != y
        print(f'  vs {t:9s} agree {np.mean(C[p]==C[t]):.3f}  P(poly wrong|{t} wrong) {np.mean(wa[wb]):.3f}  same wrong class {np.mean(C[p][wa&wb]==C[t][wa&wb]):.3f}  '
              f'both wrong {np.sum(wa&wb)}  only poly right {np.sum(~wa&wb)}  only {t} right {np.sum(wa&~wb)}  both right {np.sum(~wa&~wb)}')
    print('  accuracy by true class (poly | lgbm | dtree):')
    for k in labels: i = y == k; print(f'    {k}: n={i.sum():5d}  {np.mean(C[p][i]==k):.3f} | {np.mean(C["lgbm_reg"][i]==k):.3f} | {np.mean(C["dtree_all"][i]==k):.3f}')
a, b = C['poly1_ols'], C['lgbm_reg']; bins = pd.cut(alc, [0, 9.5, 10, 10.5, 11, 11.5, 12, 12.65, 20])
g = pd.DataFrame(dict(bin=bins, poly=a == y, lgbm=b == y)).groupby('bin', observed=True).mean().round(3); print('\naccuracy by alcohol bin (poly1 | lgbm):'); print(g.to_string())
print('\nclass counts poly1', np.bincount(a)[3:], 'poly3', np.bincount(C['poly3_ridge'])[3:], 'lgbm', np.bincount(b)[3:], 'true', np.bincount(y)[3:])
