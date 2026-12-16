"""E56: contrastive embeddings of the wines S5 predicts as 5, to separate the wrong ones (true class != 5).

Per S5 fold: encoder = MLP on the 10 non-alcohol features (standardised + power transform), trained on the training-part
wines S5 predicts as 5. Two objectives: supervised contrastive (SupCon, labels = true quality) and self-supervised
(SimCLR/NT-Xent, two noisy+masked views of each wine, no labels). Held-out predicted-5 wines are scored by the share of
non-5 among their 25 nearest training wines in embedding space, and by a logistic regression on the embedding. Controls:
the same two scorers on the raw features, and a LightGBM on the raw features. AUC is for "wrong" vs "right".
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from tree_error_analysis import s5_oof  # noqa: E402
from alcohol_zone_chem import NOALC  # noqa: E402
from common import ROOT, TARGET, load_data  # noqa: E402

torch.set_num_threads(8)
d = load_data()[0]
y = d[TARGET].to_numpy()
p = s5_oof(d, y, np.sort(np.unique(y)))
X = d[NOALC].to_numpy()
EPOCHS, BATCH, TEMP, K = 60, 256, 0.1, 25


def encoder():
    return nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16))


def supcon(z, lab, t=TEMP):
    z = F.normalize(z, dim=1)
    sim = z @ z.T / t
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (lab[:, None] == lab[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.sum(1) > 0
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def view(x):
    x = x + 0.3 * torch.randn_like(x)
    return x * (torch.rand_like(x) > 0.2)


def train(Z, lab, mode, seed):
    torch.manual_seed(seed)
    enc = encoder()
    opt = torch.optim.Adam(enc.parameters(), 1e-3, weight_decay=1e-4)
    Zt, lt = torch.tensor(Z, dtype=torch.float32), torch.tensor(lab)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(Zt)).split(BATCH):
            if len(i) < 8:
                continue
            if mode == "supcon":
                loss = supcon(enc(Zt[i]), lt[i])
            else:   # NT-Xent: the two views of a wine are the only positives
                z = torch.cat([enc(view(Zt[i])), enc(view(Zt[i]))])
                loss = supcon(z, torch.cat([torch.arange(len(i))] * 2))
            opt.zero_grad(); loss.backward(); opt.step()
    return enc


def embed(enc, Z):
    with torch.no_grad():
        return F.normalize(enc(torch.tensor(Z, dtype=torch.float32)), dim=1).numpy()


def knn_score(Etr, wtr, Ete):
    idx = NearestNeighbors(n_neighbors=K).fit(Etr).kneighbors(Ete)[1]
    return wtr[idx].mean(1)


def lr_score(Etr, wtr, Ete):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(Etr, wtr).predict_proba(Ete)[:, 1]


names = ["raw kNN", "raw logistic", "raw LightGBM", "SupCon kNN", "SupCon logistic", "SimCLR kNN", "SimCLR logistic"]
S = {n: np.full(len(d), np.nan) for n in names}
SEEDS = (0, 1)
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    tr, te = a[p[a] == 5], b[p[b] == 5]
    pt = make_pipeline(StandardScaler(), PowerTransformer()).fit(X[tr])
    Ztr, Zte = pt.transform(X[tr]), pt.transform(X[te])
    wtr = (y[tr] != 5).astype(float)
    S["raw kNN"][te] = knn_score(Ztr, wtr, Zte)
    S["raw logistic"][te] = lr_score(Ztr, wtr, Zte)
    S["raw LightGBM"][te] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=100,
                                               subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                                               verbose=-1, random_state=0).fit(Ztr, wtr).predict_proba(Zte)[:, 1]
    for mode, tag in (("supcon", "SupCon"), ("simclr", "SimCLR")):
        ks, ls = [], []
        for sd in SEEDS:
            enc = train(Ztr, y[tr], mode, sd)
            Etr, Ete = embed(enc, Ztr), embed(enc, Zte)
            ks.append(knn_score(Etr, wtr, Ete)); ls.append(lr_score(Etr, wtr, Ete))
        S[f"{tag} kNN"][te] = np.mean(ks, 0); S[f"{tag} logistic"][te] = np.mean(ls, 0)
    print("fold done", flush=True)
m = p == 5
wrong = y[m] != 5
print(f"S5 predicts 5 for {m.sum()} wines, {wrong.sum()} wrong ({wrong.mean():.3f})")
rows = []
for n in names:
    s = S[n][m]
    f = s >= np.quantile(s, 0.9)
    r = dict(model=n, auc_wrong=roc_auc_score(wrong, s), top10_wrong_rate=wrong[f].mean(), caught_top10=wrong[f].sum() / wrong.sum())
    for t in (4, 6, 7):
        sel = (y[m] == t) | (y[m] == 5)
        r[f"auc_{t}"] = roc_auc_score(y[m][sel] == t, s[sel])
    rows.append(r)
r = pd.DataFrame(rows)
print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
r.to_csv(ROOT / "results" / "contrastive_5.csv", index=False, float_format="%.6f")
