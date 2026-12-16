"""E57: how confident is S5 when it predicts 5 and is wrong? S5 is a regression tree on alcohol, so its only 'confidence'
is the leaf score (and its distance to the cut points) plus the class mix of the wines in that leaf. Compares the OOF
score of right and wrong 5s and the true-class mix by score band."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data  # noqa: E402

d = load_data()[0]
y = d[TARGET].to_numpy()
labels = np.sort(np.unique(y))
s = np.zeros(len(y))
A = d[["alcohol"]]
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(A, y):
    s[b] = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42).fit(A.iloc[a], y[a]).predict(A.iloc[b])
th = fit_thresholds_cd(y, s, labels)
p = apply_thresholds(s, th, labels)
print("cut points", np.round(th, 3))
m = p == 5
df = pd.DataFrame(dict(score=s[m], alcohol=d.alcohol[m].to_numpy(), y=y[m], wrong=y[m] != 5))
print(len(df), "predicted 5;", round(df.wrong.mean(), 4), "wrong")
print(df.groupby("wrong")[["score", "alcohol"]].agg(["mean", "std"]).round(3))
df["band"] = pd.qcut(df.score, 6, duplicates="drop")
g = df.groupby("band", observed=True).agg(wines=("y", "size"), score_min=("score", "min"), score_max=("score", "max"),
                                          alcohol=("alcohol", "mean"), share_5=("wrong", lambda x: 1 - x.mean()),
                                          share_6=("y", lambda x: (x == 6).mean()), share_le4=("y", lambda x: (x <= 4).mean()),
                                          share_ge7=("y", lambda x: (x >= 7).mean())).reset_index()
g["band"] = g.band.astype(str)
print(g.round(3).to_string(index=False))
g.to_csv(ROOT / "results" / "s5_confidence.csv", index=False, float_format="%.6f")
