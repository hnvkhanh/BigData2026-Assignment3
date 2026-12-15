"""E45: IsolationForest as a "likely wrong prediction" detector with a fallback, on top of the alcohol-only tree.

Idea: fit an IsolationForest on the 11 features of the training fold, flag the most anomalous q % of the held-out
wines, and replace the base prediction for just those wines with a fallback. If anomalous wines are where the base
model is wrong, the fallback should gain QWK.

Base model: the E34 depth-3 alcohol tree (min leaf 100), the S5 submission.
Fallbacks for flagged wines:
    to_middle       the class of the median training score (the "safe" class)
    step_in         one class toward that middle class
    step_out        one class away from it
    second_choice   the class on the other side of the nearest cut point (the runner-up class of the score)
    swap_gb         the prediction of an 11-feature boosted model (HistGradientBoostingRegressor, a fast stand-in
                    for lgbm_reg), with its own inner-OOF cut points
    swap_gb_random  control: swap the same number of randomly chosen wines to the boosted model (mean of 20 draws)
References: the tree alone and the boosted model on every wine.

Detector quality: AUC of the anomaly score (-score_samples) for "prediction wrong", "off by 2 or more classes" and
"true class is 3, 4 or 8"; error rate inside and outside the flagged set.

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points fitted on 4-fold inner OOF
scores of each outer training set; the IsolationForest sees only the outer training set.

Usage:  .venv/Scripts/python src/alcohol_isoforest.py      (about 20 s)
Writes results/alcohol_isoforest_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
FLAG_RATES = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
N_RANDOM = 20


def tree():
    return DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)


def gb():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                         random_state=0)


def fit_predict(make, X, y, tr, va, labels, seed):
    """Score and class of the held-out wines, with cut points fitted on 4-fold inner OOF scores."""
    Xtr, ytr = X[tr], y[tr]
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
        s[b] = make().fit(Xtr[a], ytr[a]).predict(Xtr[b])
    thr = fit_thresholds(ytr, s, labels)
    m = make().fit(Xtr, ytr)
    sv = m.predict(X[va])
    return sv, apply_thresholds(sv, thr, labels), thr, float(np.median(m.predict(Xtr)))


def second_choice(score, thr, labels):
    """The class on the other side of the cut point nearest to each score."""
    i = np.searchsorted(thr, score)                       # index of the predicted class
    j = np.abs(score[:, None] - thr[None, :]).argmin(1)   # nearest cut point, between labels[j] and labels[j + 1]
    return np.where(i > j, labels[j], labels[j + 1])


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    A = train[["alcohol"]].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            yv = y[va]
            s_t, p_t, thr_t, mid_s = fit_predict(tree, A, y, tr, va, labels, seed * 10 + k)
            _, p_g, _, _ = fit_predict(gb, X, y, tr, va, labels, seed * 10 + k)
            anom = -IsolationForest(n_estimators=300, random_state=seed * 10 + k).fit(X[tr]).score_samples(X[va])
            base, wrong = qwk(yv, p_t), p_t != yv
            mid = apply_thresholds(np.array([mid_s]), thr_t, labels)[0]
            common = dict(seed=seed, fold=k, qwk_tree=base, qwk_gb=qwk(yv, p_g),
                          auc_wrong=roc_auc_score(wrong, anom), auc_off2=roc_auc_score(np.abs(p_t - yv) >= 2, anom),
                          auc_rare=roc_auc_score(np.isin(yv, [3, 4, 8]), anom))
            alts = dict(to_middle=np.full_like(p_t, mid), step_in=p_t + np.sign(mid - p_t),
                        step_out=np.clip(p_t - np.sign(mid - p_t), labels[0], labels[-1]),
                        second_choice=second_choice(s_t, thr_t, labels), swap_gb=p_g)
            rng = np.random.default_rng(seed * 10 + k)
            for q in FLAG_RATES:
                f = anom >= np.quantile(anom, 1 - q)
                r = dict(common, flag_rate=q, err_flagged=wrong[f].mean(), err_rest=wrong[~f].mean())
                for name, alt in alts.items():
                    p = p_t.copy()
                    p[f] = alt[f]
                    r[f"d_{name}"] = qwk(yv, p) - base
                rand = []
                for _ in range(N_RANDOM):
                    g = rng.permutation(len(va)) < f.sum()
                    p = p_t.copy()
                    p[g] = p_g[g]
                    rand.append(qwk(yv, p) - base)
                r["d_swap_gb_random"] = np.mean(rand)
                rows.append(r)
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_isoforest_folds.csv", index=False, float_format="%.6f")

    fallbacks = ["to_middle", "step_in", "step_out", "second_choice", "swap_gb", "swap_gb_random"]
    summ = []
    for q, f in folds.groupby("flag_rate"):
        r = dict(flag_rate=q, qwk_tree=f.qwk_tree.mean(), qwk_gb=f.qwk_gb.mean(), auc_wrong=f.auc_wrong.mean(),
                 auc_off2=f.auc_off2.mean(), auc_rare=f.auc_rare.mean(), err_flagged=f.err_flagged.mean(),
                 err_rest=f.err_rest.mean())
        for name in fallbacks:
            r[f"d_{name}"] = f[f"d_{name}"].mean()
            r[f"better_{name}"] = int((f[f"d_{name}"] > 0).sum())
            r[f"worse_{name}"] = int((f[f"d_{name}"] < 0).sum())
        d = f.d_swap_gb - f.d_swap_gb_random
        r["if_minus_random"], r["if_minus_random_sd"] = d.mean(), d.std(ddof=0)
        h = f.qwk_tree + f.d_swap_gb - f.qwk_gb
        r["hybrid_minus_gb"], r["hybrid_minus_gb_sd"] = h.mean(), h.std(ddof=0)
        r["better_hybrid_vs_gb"], r["worse_hybrid_vs_gb"] = int((h > 0).sum()), int((h < 0).sum())
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_isoforest_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summ.T.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
