"""E64: nested CV random search of LGBMRegressor hyperparameters (E06's `lgbm_reg` is hand-chosen).

80 random settings + the E06 setting (LGBM_BASE, 800 trees). Space: learning_rate {.005,.01,.02,.05}, n_estimators
{200,400,800,1500}, num_leaves {3,5,7,15,31}, min_child_samples {20,50,100,200,400}, subsample {.5,.7,.9,1},
colsample_bytree {.5,.7,1}, reg_lambda {0,1,5,20,50}.
Protocol: outer 5-fold StratifiedKFold with seeds 2026 and 2027 (10 outer folds). In each outer training set a setting is
scored by 4-fold inner OOF predictions with `fit_thresholds_cd` cut points (inner QWK); the setting is then refitted on the
outer training set and scored on the held-out fold with those cut points (outer QWK). Per-setting mean outer QWK is
optimistic for the best of 81; nested selection (each outer fold picks the best inner QWK, scored on its held-out fold) is the
honest "tune, then predict" score.

Writes results/lgbm_search_{configs,selection}.csv.   Usage: python src/lgbm_search.py            (the search, about 2 minutes on 28 cores)
       python src/lgbm_search.py --submit   (best setting -> submissions/lgbm_searched.csv)
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
N_RANDOM = 80
SPACE = dict(learning_rate=[0.005, 0.01, 0.02, 0.05], n_estimators=[200, 400, 800, 1500], num_leaves=[3, 5, 7, 15, 31],
             min_child_samples=[20, 50, 100, 200, 400], subsample=[0.5, 0.7, 0.9, 1.0], colsample_bytree=[0.5, 0.7, 1.0],
             reg_lambda=[0, 1, 5, 20, 50])
E06 = dict(learning_rate=0.01, n_estimators=800, num_leaves=7, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
           reg_lambda=5.0)


def configs():
    rng = np.random.default_rng(0)
    out = [E06]
    while len(out) < N_RANDOM + 1:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        if c not in out and {**c, "reg_lambda": float(c["reg_lambda"])} != E06:
            out.append(c)
    return out


def model(c, seed=42):
    p = dict(LGBM_BASE, **c, random_state=seed, n_jobs=1)
    p["subsample_freq"] = 1 if c["subsample"] < 1 else 0
    return LGBMRegressor(**p)


def job(o, ci, c, Xtr, ytr, Xva, yva, labels):
    s = np.zeros(len(ytr))
    for i, j in StratifiedKFold(4, shuffle=True, random_state=0).split(Xtr, ytr):
        s[j] = model(c).fit(Xtr.iloc[i], ytr[i]).predict(Xtr.iloc[j])
    thr = fit_thresholds_cd(ytr, s, labels)
    inner = qwk(ytr, apply_thresholds(s, thr, labels))
    outer = qwk(yva, apply_thresholds(model(c).fit(Xtr, ytr).predict(Xva), thr, labels))
    return o, ci, inner, outer


def label(c):
    return f"lr={c['learning_rate']}, trees={c['n_estimators']}, leaves={c['num_leaves']}, minleaf={c['min_child_samples']}, sub={c['subsample']}, col={c['colsample_bytree']}, lambda={c['reg_lambda']}"


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    cfgs = configs()
    outers = [(tr, va) for seed in (2026, 2027) for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
    res = Parallel(n_jobs=26)(delayed(job)(o, ci, c, X.iloc[tr], y[tr], X.iloc[va], y[va], labels)
                              for o, (tr, va) in enumerate(outers) for ci, c in enumerate(cfgs))
    inner, outer = np.zeros((len(outers), len(cfgs))), np.zeros((len(outers), len(cfgs)))
    for o, ci, i, q in res:
        inner[o, ci], outer[o, ci] = i, q
    names = [label(c) for c in cfgs]
    df = pd.DataFrame(dict(config=names, qwk_mean=outer.mean(0), qwk_sd=outer.std(0, ddof=1), inner_qwk_mean=inner.mean(0),
                           minus_e06=outer.mean(0) - outer[:, 0].mean(), folds_better_than_e06=(outer > outer[:, [0]]).sum(0)))
    df = df.sort_values("qwk_mean", ascending=False)
    df.to_csv(RESULTS / "lgbm_search_configs.csv", index=False, float_format="%.5f")
    pick = inner.argmax(1)
    nested = outer[np.arange(len(outers)), pick]
    diff = nested - outer[:, 0]
    sel = pd.DataFrame([dict(qwk_mean=nested.mean(), qwk_sd=nested.std(ddof=1), minus_e06=diff.mean(), minus_e06_sd=diff.std(ddof=1),
                             folds_better=int((diff > 0).sum()), folds_worse=int((diff < 0).sum()),
                             best_fixed_setting_mean=outer.mean(0).max(), e06_mean=outer[:, 0].mean(),
                             spearman_inner_vs_outer=pd.Series(inner.mean(0)).corr(pd.Series(outer.mean(0)), method="spearman"),
                             configs_chosen="; ".join(f"{k} ({v})" for k, v in Counter(names[i] for i in pick).most_common()))])
    sel.to_csv(RESULTS / "lgbm_search_selection.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(f"{len(cfgs)} settings x {len(outers)} outer folds in {time.time() - t0:.0f}s")
    print("E06 setting: %.4f +/- %.4f" % (outer[:, 0].mean(), outer[:, 0].std(ddof=1)))
    print("top 10:\n", df.head(10).round(4).to_string(index=False))
    print("bottom 3:\n", df.tail(3).round(4).to_string(index=False))
    print("nested:", sel.drop(columns="configs_chosen").round(4).to_string(index=False))
    print("chosen:", sel.configs_chosen[0])
    print("settings better than E06 on mean: %d of %d; spread of means: %.4f-%.4f" % ((df.minus_e06 > 0).sum(), len(df), df.qwk_mean.min(), df.qwk_mean.max()))


BEST = dict(learning_rate=0.005, n_estimators=400, num_leaves=15, min_child_samples=100, subsample=0.9, colsample_bytree=1.0,
            reg_lambda=1)  # top row of results/lgbm_search_configs.csv


def submit(name="lgbm_searched", seeds=(42, 0, 1)):
    """Best searched setting -> submissions/<name>.csv: 5-fold OOF scores (mean of seeds) give the cut points; the same seeds
    are refitted on all of train and their mean test score is cut with them. Refuses to overwrite."""
    from common import SUBMISSIONS, folds, write_submission
    train, test = load_data()
    X, y, Xt = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    base = folds(y)
    oof = np.zeros(len(y))
    for sd in seeds:
        for tr, va in base:
            oof[va] += model(BEST, sd).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]) / len(seeds)
    test_score = np.mean([model(BEST, sd).fit(X, y).predict(Xt) for sd in seeds], axis=0)
    thr = fit_thresholds_cd(y, oof, labels)
    print("OOF QWK (cut points fitted on the same rows, optimistic):", round(qwk(y, apply_thresholds(oof, thr, labels)), 4))
    print("cut points:", np.round(np.sort(thr), 3))
    pred = apply_thresholds(test_score, thr, labels)
    path = SUBMISSIONS / f"{name}.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    write_submission(test["id"], pred, name)
    print("wrote", path, dict(zip(*np.unique(pred, return_counts=True))))


if __name__ == "__main__":
    submit() if "--submit" in sys.argv else main()
