"""E69: does the MLP make the same mistakes as the tree and boosted models?

Held-out classes for each model (cut points fitted on 4/5 of its OOF scores, applied to the other 1/5; outer
StratifiedKFold seed 2026, as in ensemble.py). Compares `mlp_face` (11 inputs) and `mlp_face_wide` (2 x 64, + alcohol
step inputs) with lgbm_reg, cat_reg, xgb_reg, rf_clf and dtree_all (E68): class agreement, P(MLP wrong | tree wrong),
same wrong class, wines only one of the two gets right; then where mlp_face_wide and lgbm_reg disagree (by error cell
and by alcohol bin). Prints only. The blend of the two is `ensemble.py --models lgbm_reg mlp_face_wide --tag lgbm_mlpwide`.

Usage:  .venv/Scripts/python src/mlp_vs_trees.py      (run src/six_families.py first for xgb_reg and dtree_all)
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from sklearn.model_selection import StratifiedKFold
from common import load_data, fit_thresholds, apply_thresholds, qwk
tr_df = load_data()[0]; y = tr_df['quality'].to_numpy(); alc = tr_df['alcohol'].to_numpy()
labels = np.sort(np.unique(y))
ms = ['mlp_face', 'mlp_face_wide', 'lgbm_reg', 'cat_reg', 'xgb_reg', 'rf_clf', 'dtree_all']
C = {}
for m in ms:
    s = np.load(f'oof/{m}.npz')['oof_score']; c = np.zeros(len(y), int)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y):
        c[va] = apply_thresholds(s[va], fit_thresholds(y[tr], s[tr], labels), labels)
    C[m] = c
for mlp in ['mlp_face', 'mlp_face_wide']:
    print(f'== {mlp}  QWK {qwk(y, C[mlp]):.4f}')
    for t in ['lgbm_reg', 'cat_reg', 'xgb_reg', 'rf_clf', 'dtree_all']:
        wa, wb = C[mlp] != y, C[t] != y
        print(f'  vs {t:9s} agree {np.mean(C[mlp]==C[t]):.3f}  P(mlp wrong|tree wrong) {np.mean(wa[wb]):.3f}  '
              f'same wrong class {np.mean(C[mlp][wa&wb]==C[t][wa&wb]):.3f}  only mlp right {np.sum(~wa&wb)}  only tree right {np.sum(wa&~wb)}')
# where do MLP-wide and lgbm disagree?
a, b = C['mlp_face_wide'], C['lgbm_reg']; d = a != b
print('\nmlp_face_wide vs lgbm_reg disagreements:', d.sum())
df = pd.DataFrame(dict(y=y[d], mlp=a[d], lgbm=b[d]))
print(df.value_counts().head(10).to_string())
bins = pd.cut(alc, [0, 9.5, 10, 10.5, 11, 11.5, 12, 12.65, 20])
g = pd.DataFrame(dict(bin=bins, d=d, mlp_right=(a == y) & d, lgbm_right=(b == y) & d)).groupby('bin', observed=True).agg(n=('d', 'size'), disagree=('d', 'sum'), mlp_right=('mlp_right', 'sum'), lgbm_right=('lgbm_right', 'sum'))
print(g.to_string())
print('\nmean predicted class:', {m: round(C[m].mean(), 3) for m in ['mlp_face_wide', 'lgbm_reg']}, 'true', round(y.mean(), 3))
print('class counts mlp_wide', np.bincount(C['mlp_face_wide'])[3:], 'lgbm', np.bincount(C['lgbm_reg'])[3:], 'true', np.bincount(y)[3:])
