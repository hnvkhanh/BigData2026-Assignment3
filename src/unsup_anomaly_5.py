"""Anomaly detectors fitted on the TRUE-5 wines (training folds of S5's CV), scoring the wines S5 predicts as 5.
Same protocol as gmm_anomaly_5.py. Higher score = more anomalous. Checks whether any detector picks out the wrong 5s."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import OneClassSVM
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from tree_error_analysis import s5_oof  # noqa: E402
from alcohol_zone_chem import NOALC  # noqa: E402
from common import ROOT, TARGET, load_data  # noqa: E402

d = load_data()[0]
y = d[TARGET].to_numpy()
p = s5_oof(d, y, np.sort(np.unique(y)))
X = d[NOALC].to_numpy()


def fit_score(name, Ztr, Zte):
    if name == "isolation forest":
        return -IsolationForest(n_estimators=300, random_state=0).fit(Ztr).score_samples(Zte)
    if name == "LOF (k=20)":
        return -LocalOutlierFactor(20, novelty=True).fit(Ztr).score_samples(Zte)
    if name == "one-class SVM (rbf)":
        return -OneClassSVM(nu=0.1, gamma="scale").fit(Ztr).score_samples(Zte)
    if name == "Mahalanobis (classical)":
        mu, S = Ztr.mean(0), np.cov(Ztr.T)
        D = Zte - mu
        return np.einsum("ij,jk,ik->i", D, np.linalg.pinv(S), D)
    if name == "Mahalanobis (robust MCD)":
        return MinCovDet(random_state=0).fit(Ztr).mahalanobis(Zte)
    if name == "kNN distance (k=10)":
        return NearestNeighbors(n_neighbors=10).fit(Ztr).kneighbors(Zte)[0].mean(1)
    if name == "PCA reconstruction (4 comp)":
        pc = PCA(4).fit(Ztr)
        return ((Zte - pc.inverse_transform(pc.transform(Zte))) ** 2).sum(1)
    if name == "max |z| over features":
        return np.abs((Zte - Ztr.mean(0)) / Ztr.std(0)).max(1)


names = ["isolation forest", "LOF (k=20)", "one-class SVM (rbf)", "Mahalanobis (classical)", "Mahalanobis (robust MCD)",
         "kNN distance (k=10)", "PCA reconstruction (4 comp)", "max |z| over features"]
S = {n: np.full(len(d), np.nan) for n in names}
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    tr = a[y[a] == 5]
    pt = make_pipeline(StandardScaler(), PowerTransformer()).fit(X[tr])
    Ztr, Zte = pt.transform(X[tr]), pt.transform(X[b])
    for n in names:
        S[n][b] = fit_score(n, Ztr, Zte)
m = p == 5
wrong = y[m] != 5
print(f"predicted 5: {m.sum()} wines, {wrong.sum()} wrong ({wrong.mean():.3f})")
rows = []
for n in names:
    s = S[n][m]
    f = s >= np.quantile(s, 0.9)
    row = dict(model=n, auc_wrong=roc_auc_score(wrong, s), top10_wrong_rate=wrong[f].mean(), caught_top10=wrong[f].sum() / wrong.sum())
    for t in (3, 4, 6, 7, 8):
        sel = (y[m] == t) | (y[m] == 5)
        row[f"auc_{t}"] = roc_auc_score(y[m][sel] == t, s[sel])
    rows.append(row)
r = pd.DataFrame(rows)
print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
r.to_csv(ROOT / "results" / "unsup_anomaly_5.csv", index=False, float_format="%.6f")
