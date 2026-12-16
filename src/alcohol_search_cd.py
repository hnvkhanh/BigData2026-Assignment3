"""E63: CV search of the alcohol-only decision tree with the fixed cut-point fitter (E52) and a wider grid than E38.

Protocol as E38 (3 outer seeds x 5 folds = 15 outer folds; in each outer training set the cut points are fitted on 4-fold
inner OOF scores), but with `fit_thresholds_cd` (E52) instead of Nelder-Mead. Two scores per setting: its mean outer QWK
(optimistic for the best of many) and nested selection (each outer fold picks the setting with the best inner QWK and only it
is scored: the honest "tune, then predict").

Grid (DecisionTreeRegressor on alcohol):
    depth 2-6 and None  x  min_samples_leaf 25/50/100/200/400  x  criterion squared_error / absolute_error
    max_leaf_nodes 4-10 x  min_samples_leaf 50/100/200  (squared_error)

Writes results/alcohol_search_cd_{configs,selection}.csv.   Usage: python src/alcohol_search_cd.py   (a few minutes)
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
BASE = dict(max_depth=3, min_samples_leaf=100, criterion="squared_error")  # S5


def grid():
    g = []
    for crit in ("squared_error", "absolute_error"):
        for d in (2, 3, 4, 5, 6, None):
            for m in (25, 50, 100, 200, 400):
                g.append(dict(max_depth=d, min_samples_leaf=m, criterion=crit))
    for L in range(4, 11):
        for m in (50, 100, 200):
            g.append(dict(max_leaf_nodes=L, min_samples_leaf=m, criterion="squared_error"))
    return g


def name(p):
    return ", ".join(f"{k.replace('min_samples_leaf', 'leaf').replace('max_depth', 'depth').replace('max_leaf_nodes', 'max_leaves').replace('criterion', 'crit')}={v}"
                     for k, v in p.items()).replace("squared_error", "mse").replace("absolute_error", "mae")


def fit(p, a, y):
    return DecisionTreeRegressor(**p, random_state=42).fit(a, y)


def one_outer(tr, va, a, y, labels, cfgs):
    out = []
    inner = list(StratifiedKFold(4, shuffle=True, random_state=0).split(a[tr], y[tr]))
    for p in cfgs:
        s = np.zeros(len(tr))
        for i, j in inner:
            s[j] = fit(p, a[tr][i], y[tr][i]).predict(a[tr][j])
        thr = fit_thresholds_cd(y[tr], s, labels)
        inner_q = qwk(y[tr], apply_thresholds(s, thr, labels))
        pred = apply_thresholds(fit(p, a[tr], y[tr]).predict(a[va]), thr, labels)
        out.append((inner_q, qwk(y[va], pred)))
    return out


def main():
    t0 = time.time()
    train, _ = load_data()
    y, a = train[TARGET].to_numpy(), train[["alcohol"]].to_numpy()
    labels = np.sort(np.unique(y))
    cfgs = grid()
    outers = [(tr, va) for seed in (2026, 2027, 2028)
              for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(a, y)]
    res = Parallel(n_jobs=15)(delayed(one_outer)(tr, va, a, y, labels, cfgs) for tr, va in outers)
    inner = np.array([[r[0] for r in fold] for fold in res])  # (15, n_cfg)
    outer = np.array([[r[1] for r in fold] for fold in res])
    names = [name(p) for p in cfgs]
    ref = names.index(name(BASE))
    df = pd.DataFrame(dict(config=names, qwk_mean=outer.mean(0), qwk_sd=outer.std(0, ddof=1), inner_qwk_mean=inner.mean(0),
                           minus_s5=outer.mean(0) - outer[:, ref].mean(),
                           folds_better_than_s5=(outer > outer[:, [ref]]).sum(0))).sort_values("qwk_mean", ascending=False)
    df.to_csv(RESULTS / "alcohol_search_cd_configs.csv", index=False, float_format="%.5f")
    pick = inner.argmax(1)
    nested = outer[np.arange(len(outer)), pick]
    diff = nested - outer[:, ref]
    sel = pd.DataFrame([dict(search="nested selection", qwk_mean=nested.mean(), qwk_sd=nested.std(ddof=1),
                             minus_s5=diff.mean(), minus_s5_sd=diff.std(ddof=1), folds_better=int((diff > 0).sum()),
                             folds_worse=int((diff < 0).sum()),
                             configs_chosen="; ".join(f"{k} ({v})" for k, v in Counter(names[i] for i in pick).most_common()))])
    sel.to_csv(RESULTS / "alcohol_search_cd_selection.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(f"{len(cfgs)} settings x {len(outers)} outer folds in {time.time() - t0:.0f}s")
    print("S5 setting (depth 3, leaf 100, mse): %.4f +/- %.4f" % (outer[:, ref].mean(), outer[:, ref].std(ddof=1)))
    print("\ntop 12 settings by mean outer QWK:\n", df.head(12).round(4).to_string(index=False))
    print("\nbest per criterion:\n", df.assign(c=df.config.str.contains("mae")).groupby("c").head(1).round(4).to_string(index=False))
    print("\nnested selection:", sel.drop(columns="configs_chosen").round(4).to_string(index=False))
    print("chosen:", sel.configs_chosen[0])
    print("worst 5:\n", df.tail(5).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
