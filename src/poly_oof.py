"""Save oof/poly1.npz (degree-1 polynomial = StandardScaler -> OLS on all 11 features) in the same format as the other base models,
so `python src/ensemble.py --models lgbm_reg poly1 --tag lgbm_poly1` can blend it. Folds from common.folds."""
import sys, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from common import load_data, folds
tr, te = load_data()[:2]; y = tr['quality'].to_numpy(); F = [c for c in tr.columns if c not in ('id', 'quality')]; Xtr = tr[F].to_numpy(); Xte = te[F].to_numpy()
mk = lambda: make_pipeline(StandardScaler(), PolynomialFeatures(1, include_bias=False), LinearRegression())
oof = np.zeros(len(y))
for a, b in folds(y): oof[b] = mk().fit(Xtr[a], y[a]).predict(Xtr[b])
np.savez('oof/poly1.npz', oof_score=oof, test_score=mk().fit(Xtr, y).predict(Xte)); print('saved', oof.shape)
