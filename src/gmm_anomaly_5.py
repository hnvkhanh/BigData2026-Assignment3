"""E55: Gaussian mixture on true-5 wines; flag the wines S5 predicts as 5 that look anomalous under it.

Per S5 fold (StratifiedKFold(5, shuffle, 42)): fit StandardScaler + PowerTransformer + GaussianMixture on the TRUE-5 wines of the training
part (10 non-alcohol features, components 1-6 chosen by BIC), score the test-part wines S5 predicts as 5 by
log-likelihood. Low likelihood = anomaly. Checks whether anomaly picks out the wrong 5s (AUC, precision at the lowest
q %) and whether re-labelling the flagged wines 6 helps QWK.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from tree_error_analysis import s5_oof  # noqa: E402
from alcohol_zone_chem import NOALC  # noqa: E402
from common import ROOT, TARGET, load_data, qwk  # noqa: E402

d = load_data()[0]
y = d[TARGET].to_numpy()
p = s5_oof(d, y, np.sort(np.unique(y)))
base = qwk(y, p)
X = d[NOALC].to_numpy()
ll = np.full(len(d), np.nan)
ks = []
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    tr = a[y[a] == 5]
    pt = make_pipeline(StandardScaler(), PowerTransformer()).fit(X[tr])
    Z = pt.transform(X[tr])
    best = min((GaussianMixture(k, covariance_type="full", n_init=3, random_state=0).fit(Z) for k in range(1, 7)),
               key=lambda g: g.bic(Z))
    ks.append(best.n_components)
    ll[b] = best.score_samples(pt.transform(X[b]))
m = p == 5
wrong = y[m] != 5
s = -ll[m]                      # high = more anomalous
print(f"components chosen per fold: {ks}")
print(f"S5 predicts 5 for {m.sum()} wines, {wrong.sum()} wrong ({wrong.mean():.3f}); AUC(anomaly -> wrong) "
      f"{roc_auc_score(wrong, s):.4f}")
for t in (3, 4, 6, 7, 8):
    sel = (y[m] == t) | (y[m] == 5)
    print(f"  AUC true {t} vs true 5 among predicted 5: {roc_auc_score(y[m][sel] == t, s[sel]):.4f} "
          f"(n={int((y[m] == t).sum())})")
rows = []
for q in (1, 2, 5, 10, 20, 30):
    f = s >= np.quantile(s, 1 - q / 100)
    yy = y.copy(); pp = p.copy(); idx = np.where(m)[0][f]; pp[idx] = 6
    rows.append(dict(flag_top_pct=q, flagged=int(f.sum()), wrong_among_flagged=wrong[f].mean(),
                     caught=wrong[f].sum() / wrong.sum(), wrong_among_rest=wrong[~f].mean(),
                     true6=int((y[idx] == 6).sum()), true5=int((y[idx] == 5).sum()), dQWK_flip_to_6=qwk(y, pp) - base))
r = pd.DataFrame(rows)
print(r.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
r.to_csv(ROOT / "results" / "gmm_anomaly_5.csv", index=False, float_format="%.6f")
