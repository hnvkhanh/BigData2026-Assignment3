"""Per-class local CV results of the final model for REPORT.md section 3.1 (a few seconds).

Same 15 folds and cut-point fitter as src/report_assets.py. Confusion counts are averaged over the three CV seeds.
Usage:  .venv/Scripts/python src/report_cv.py        Writes results/report_cv_{classes,confusion}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data  # noqa: E402
from report_assets import ALC, tree  # noqa: E402

train, _ = load_data()
y = train[TARGET].to_numpy()
labels, make = np.unique(y), tree()
cms, overall = [], []
for seed in (2026, 2027, 2028):
    p = np.zeros(len(y), int)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
        X, yt, s = train.iloc[tr].reset_index(drop=True), y[tr], np.zeros(len(tr))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(X, yt):
            s[b] = make().fit(X.iloc[a][ALC], yt[a]).predict(X.iloc[b][ALC])
        score = make().fit(X[ALC], yt).predict(train.iloc[va][ALC])
        p[va] = apply_thresholds(score, fit_thresholds_cd(yt, s, labels), labels)
    cms.append(confusion_matrix(y, p, labels=labels))
    d = np.abs(p - y)
    overall.append([(d == 0).mean(), (d <= 1).mean(), d.mean()])
cm = np.mean(cms, axis=0)
pd.DataFrame(cm, index=labels, columns=labels).rename_axis("actual").to_csv(ROOT / "results/report_cv_confusion.csv",
                                                                         float_format="%.1f")
out = pd.DataFrame(dict(quality=labels, wines=cm.sum(1), predicted=cm.sum(0), recall=np.diag(cm) / cm.sum(1),
                        precision=np.diag(cm) / np.where(cm.sum(0) > 0, cm.sum(0), np.nan)))
out.to_csv(ROOT / "results/report_cv_classes.csv", index=False, float_format="%.4f")
print(out.round(3).to_string(index=False))
print("accuracy, within one class, mean absolute error:", np.mean(overall, axis=0).round(4))
