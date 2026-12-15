"""E49: the reverse of E48. Predict from the chemistry without alcohol; use alcohol to flag likely-wrong predictions.

Base model: LightGBM regression (LGBM_BASE, 800 trees) on the 10 features without alcohol, with QWK cut points
(E28 put this model at about 0.15 QWK).

Detectors on alcohol (each score a percentile against the scoring forest's own training wines):
    pooled_alc      one IsolationForest on alcohol, all classes: flags wines with unusual alcohol
    class_alc       one IsolationForest on alcohol per quality class; a wine is scored by the forest of its predicted
                    class: "is this wine's alcohol typical for the class it was predicted as?"
The q % most anomalous held-out wines are flagged (q = 2-90 %).

Fallbacks for flagged wines:
    to_middle, step_in, step_out, second_choice      as in E45 (on the chemistry model's score and cut points)
    best_fit        the class among (predicted - 1, predicted, predicted + 1) whose alcohol forest finds the wine
                    least anomalous
    swap_tree       the alcohol tree's prediction (E34, S5)
    swap_tree_random  control: the same number of random wines swapped to the tree (mean of 20 draws)
References: the chemistry model, the alcohol tree and lgbm_reg (all 11 features) alone.

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points from 4-fold inner OOF
scores; forests fitted on the outer training set only.

Usage:  .venv/Scripts/python src/alcohol_gate.py      (about 3 minutes)
Writes results/alcohol_gate_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_isoforest import N_RANDOM, fit_predict, second_choice, tree  # noqa: E402
from base_models import LGBM_BASE  # noqa: E402
from class_isoforest import Forest  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
FLAG_RATES = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90)
NOALC = [f for f in FEATURES if f != "alcohol"]
FALLBACKS = ["to_middle", "step_in", "step_out", "second_choice", "best_fit", "swap_tree", "swap_tree_random"]


def lgbm():
    return LGBMRegressor(n_estimators=800, **LGBM_BASE)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    Xn, A = train[NOALC].to_numpy(), train[["alcohol"]].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            fs = seed * 10 + k
            yv = y[va]
            s_c, p_c, thr_c, mid_s = fit_predict(lgbm, Xn, y, tr, va, labels, fs)
            _, p_t, _, _ = fit_predict(tree, A, y, tr, va, labels, fs)
            _, p_all, _, _ = fit_predict(lgbm, X, y, tr, va, labels, fs)
            base, wrong = qwk(yv, p_c), p_c != yv
            mid = apply_thresholds(np.array([mid_s]), thr_c, labels)[0]

            pct_c = np.column_stack([Forest(A[tr][y[tr] == c], fs).pct(A[va]) for c in labels])
            ci = np.searchsorted(labels, p_c)
            anom = {"pooled_alc": Forest(A[tr], fs).pct(A[va]), "class_alc": pct_c[np.arange(len(va)), ci]}
            cand = np.clip(ci[:, None] + np.array([-1, 0, 1]), 0, len(labels) - 1)
            best = labels[cand[np.arange(len(va)), np.take_along_axis(pct_c, cand, 1).argmin(1)]]
            alts = dict(to_middle=np.full_like(p_c, mid), step_in=p_c + np.sign(mid - p_c),
                        step_out=np.clip(p_c - np.sign(mid - p_c), labels[0], labels[-1]),
                        second_choice=second_choice(s_c, thr_c, labels), best_fit=best, swap_tree=p_t)
            rng = np.random.default_rng(fs)
            for det, a in anom.items():
                common = dict(seed=seed, fold=k, detector=det, qwk_chem=base, qwk_tree=qwk(yv, p_t),
                              qwk_lgbm_all=qwk(yv, p_all), auc_wrong=roc_auc_score(wrong, a),
                              auc_off2=roc_auc_score(np.abs(p_c - yv) >= 2, a))
                for q in FLAG_RATES:
                    f = a >= np.quantile(a, 1 - q)
                    r = dict(common, flag_rate=q, err_flagged=wrong[f].mean(), err_rest=wrong[~f].mean())
                    for name, alt in alts.items():
                        p = p_c.copy()
                        p[f] = alt[f]
                        r[f"qwk_{name}"] = qwk(yv, p)
                    rand = []
                    for _ in range(N_RANDOM):
                        g = rng.permutation(len(va)) < f.sum()
                        p = p_c.copy()
                        p[g] = p_t[g]
                        rand.append(qwk(yv, p))
                    r["qwk_swap_tree_random"] = np.mean(rand)
                    rows.append(r)
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_gate_folds.csv", index=False, float_format="%.6f")
    summ = []
    for (det, q), f in folds.groupby(["detector", "flag_rate"], sort=False):
        r = dict(detector=det, flag_rate=q, qwk_chem=f.qwk_chem.mean(), qwk_tree=f.qwk_tree.mean(),
                 qwk_lgbm_all=f.qwk_lgbm_all.mean(), auc_wrong=f.auc_wrong.mean(), auc_off2=f.auc_off2.mean(),
                 err_flagged=f.err_flagged.mean(), err_rest=f.err_rest.mean())
        for name in FALLBACKS:
            r[f"qwk_{name}"] = f[f"qwk_{name}"].mean()
        d = f.qwk_swap_tree - f.qwk_tree
        r.update(swap_minus_tree=d.mean(), swap_minus_tree_sd=d.std(ddof=0), swap_better_tree=int((d > 0).sum()),
                 swap_worse_tree=int((d < 0).sum()))
        d = f.qwk_swap_tree - f.qwk_swap_tree_random
        r.update(swap_minus_random=d.mean(), swap_minus_random_sd=d.std(ddof=0))
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_gate_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_rows", 200):
        print(summ.set_index(["detector", "flag_rate"]).T.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
