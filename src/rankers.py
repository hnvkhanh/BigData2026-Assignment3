"""E62: learning-to-rank models as ordinal regressors: A = LightGBM LGBMRanker (LambdaRank), B = XGBoost XGBRanker (rank:pairwise).

A ranker only learns an order, so its output is a score with an arbitrary scale; as for every model here, QWK cut points
turn it into classes. Rankers need query groups and the wines have none, so the training rows of each fold are shuffled
and cut into random groups (`group` = rows per group; 'all' = one group). Label gain for LambdaRank: 'linear' (gain = quality
code, 0..5) or LightGBM's default 2^l - 1 (the top grades dominate). Reference: LGBMRegressor with the same trees (`lgbm_reg`).

Same protocol as ensemble.py's single models: 5-fold base OOF (seed 42), cut points fitted by `fit_thresholds_cd` on 4/5 of
the OOF rows, scored on the other 1/5 (outer seed 2026); mean of 3 model seeds. Also reports how many wines each model
gets wrong that lgbm_reg gets right, and the reverse.

Writes results/rankers.csv, results/rankers_summary.csv.
Usage:  python src/rankers.py           (the experiment)
        python src/rankers.py --submit  (best ranker -> submissions/lambdarank_lgbm.csv)            (the experiment)
        python src/rankers.py --submit   (writes submissions/lambdarank_lgbm.csv)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, folds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = [42, 0, 1]
N_TREES = 800
XGB = dict(learning_rate=0.01, max_depth=3, min_child_weight=20, subsample=0.7, colsample_bytree=0.7, reg_lambda=5.0,
           n_estimators=N_TREES, tree_method="hist", n_jobs=1, verbosity=0)


def groups_for(n, group, rng):
    """Shuffled row order and the group sizes (random chunks of ~`group` rows; None = one group)."""
    order = rng.permutation(n)
    if group is None:
        return order, [n]
    k = max(1, n // group)
    return order, [len(c) for c in np.array_split(np.arange(n), k)]


def fit_predict(cfg, X_tr, c_tr, X_va, seed):
    kind, group, gain = cfg
    rng = np.random.default_rng(seed)
    if kind == "reg":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=N_TREES, **dict(LGBM_BASE, random_state=seed, n_jobs=1)).fit(X_tr, c_tr).predict(X_va)
    order, sizes = groups_for(len(c_tr), group, rng)
    X_o, c_o = X_tr.iloc[order], c_tr[order]
    if kind == "lgbm_rank":
        from lightgbm import LGBMRanker
        extra = {"label_gain": list(range(6))} if gain == "linear" else {}
        m = LGBMRanker(objective="lambdarank", n_estimators=N_TREES, lambdarank_truncation_level=min(len(c_o), max(sizes)), n_jobs=1,
                       **dict(LGBM_BASE, random_state=seed), **extra)
        return m.fit(X_o, c_o, group=sizes).predict(X_va)
    if kind == "xgb_rank":
        from xgboost import XGBRanker
        m = XGBRanker(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=8,
                      random_state=seed, **XGB)
        return m.fit(X_o, c_o, group=sizes).predict(X_va)
    raise ValueError(kind)


CONFIGS = {
    "lgbm_reg (reference)": ("reg", None, None),
    "A lgbm lambdarank, groups 200, linear gain": ("lgbm_rank", 200, "linear"),
    "A lgbm lambdarank, groups 200, default gain": ("lgbm_rank", 200, "default"),
    "A lgbm lambdarank, groups 1000, linear gain": ("lgbm_rank", 1000, "linear"),
    "A lgbm lambdarank, groups 6000 (LightGBM caps a query at 10000 rows), linear gain": ("lgbm_rank", 6000, "linear"),
    "B xgb pairwise, groups 200": ("xgb_rank", 200, None),
    "B xgb pairwise, groups 1000": ("xgb_rank", 1000, None),
    "B xgb pairwise, one group": ("xgb_rank", None, None),
}


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    codes = np.searchsorted(labels, y)
    base = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    jobs = [(n, s, f) for n in CONFIGS for s in SEEDS for f in range(len(base))]
    res = Parallel(n_jobs=26)(delayed(fit_predict)(CONFIGS[n], X.iloc[base[f][0]], codes[base[f][0]], X.iloc[base[f][1]], s)
                              for n, s, f in jobs)
    print(f"fitted {len(jobs)} models in {time.time() - t0:.0f}s")
    oof = {(n, s): np.zeros(len(y)) for n in CONFIGS for s in SEEDS}
    for (n, s, f), p in zip(jobs, res):
        oof[(n, s)][base[f][1]] = p
    ref_pred = {}
    rows = []
    for n in CONFIGS:
        for s in SEEDS:
            sc = oof[(n, s)]
            q, pred = [], np.zeros(len(y), int)
            for tr, va in outer:
                t = fit_thresholds_cd(y[tr], sc[tr], labels)
                pred[va] = apply_thresholds(sc[va], t, labels)
                q.append(qwk(y[va], pred[va]))
            if n.startswith("lgbm_reg") and s == SEEDS[0]:
                ref_pred = pred.copy()
            rows.append(dict(model=n, seed=s, qwk=np.mean(q), accuracy=(pred == y).mean(), spearman=pd.Series(sc).corr(
                pd.Series(y), method="spearman"), n_classes=len(np.unique(pred)), pred=pred))
    out = pd.DataFrame(rows)
    ref_rows = out[out.model.str.startswith("lgbm_reg")]
    ref_score = oof[("lgbm_reg (reference)", SEEDS[0])]
    for i, r in out.iterrows():
        rp = ref_pred
        out.loc[i, "wrong_where_ref_right"] = int(((r.pred != y) & (rp == y)).sum())
        out.loc[i, "right_where_ref_wrong"] = int(((r.pred == y) & (rp != y)).sum())
        out.loc[i, "agree_with_ref"] = (r.pred == rp).mean()
        out.loc[i, "corr_with_ref_score"] = np.corrcoef(oof[(r.model, r.seed)], ref_score)[0, 1]
    out = out.drop(columns="pred")
    out.to_csv(RESULTS / "rankers.csv", index=False, float_format="%.5f")
    sm = out.groupby("model", sort=False).agg(qwk=("qwk", "mean"), qwk_sd=("qwk", "std"), accuracy=("accuracy", "mean"),
                                              spearman=("spearman", "mean"), agree_with_ref=("agree_with_ref", "mean"),
                                              wrong_where_ref_right=("wrong_where_ref_right", "mean"),
                                              right_where_ref_wrong=("right_where_ref_wrong", "mean"),
                                              corr_with_ref_score=("corr_with_ref_score", "mean"))
    sm.to_csv(RESULTS / "rankers_summary.csv", float_format="%.4f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(sm.round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__" and "--submit" not in sys.argv:
    main()


def submit(cfg_name="A lgbm lambdarank, groups 200, default gain", name="lambdarank_lgbm"):
    """Best ranker of E62 -> submissions/<name>.csv. OOF scores (mean of the 3 seeds) give the cut points; the same 3 seeds are
    refitted on all of train and their mean score on test is cut with them. Refuses to overwrite an existing file."""
    from common import SUBMISSIONS, write_submission
    train, test = load_data()
    X, y, Xt = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    codes = np.searchsorted(labels, y)
    base = folds(y)
    cfg = CONFIGS[cfg_name]
    oof_jobs = [(s, f) for s in SEEDS for f in range(len(base))]
    oof_res = Parallel(n_jobs=15)(delayed(fit_predict)(cfg, X.iloc[base[f][0]], codes[base[f][0]], X.iloc[base[f][1]], s)
                                  for s, f in oof_jobs)
    oof = np.zeros(len(y))
    for (s, f), p in zip(oof_jobs, oof_res):
        oof[base[f][1]] += p / len(SEEDS)
    test_score = np.mean(Parallel(n_jobs=3)(delayed(fit_predict)(cfg, X, codes, Xt, s) for s in SEEDS), axis=0)
    thr = fit_thresholds_cd(y, oof, labels)
    print("OOF QWK (cut points fitted on the same rows, optimistic):", round(qwk(y, apply_thresholds(oof, thr, labels)), 4))
    print("cut points:", np.round(np.sort(thr), 3))
    pred = apply_thresholds(test_score, thr, labels)
    path = SUBMISSIONS / f"{name}.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    write_submission(test["id"], pred, name)
    print("wrote", path, dict(zip(*np.unique(pred, return_counts=True))))
    print("train class shares:", dict(zip(labels, np.round(np.bincount(codes) / len(codes), 3))))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--submit":
    submit()
