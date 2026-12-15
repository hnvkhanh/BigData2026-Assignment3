"""E48: class-conditional IsolationForest on the chemistry without alcohol, as a "likely wrong prediction" gate.

E45 fitted one IsolationForest on all 11 features and all classes, so it could only ask "is this wine unusual?".
Here each forest sees one class and the 10 chemistry features without alcohol:

    forest_c = IsolationForest fitted on the training wines of class c, features = FEATURES minus alcohol

A held-out wine predicted as class c by the alcohol tree is scored by forest_c, which asks "does this wine's
chemistry look like the class it was predicted as?". Alcohol is left out because the base model already uses
it: the gate should bring in information the tree does not have.

Detectors (each anomaly score is turned into a percentile against the scoring forest's own training wines, so the
six class forests are on one scale; flagged = the q % most anomalous held-out wines):
    pooled_all      one forest, all classes, all 11 features (= E45)
    pooled_noalc    one forest, all classes, 10 features without alcohol (isolates the effect of dropping alcohol)
    class_noalc     forest of the predicted class, 10 features without alcohol (the E48 idea)

Fallbacks for flagged wines: the E45 set (to_middle, step_in, step_out, second_choice, swap_gb, swap_gb_random), plus
    best_fit        the class among (predicted - 1, predicted, predicted + 1) whose forest finds the wine least
                    anomalous (lowest percentile); uses the class forests whatever the detector

Base model: the E34 depth-3 alcohol tree (S5). Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15
folds; QWK cut points from 4-fold inner OOF scores; forests fitted on the outer training set only.

Usage:  .venv/Scripts/python src/class_isoforest.py      (about 1 minute)
Writes results/class_isoforest_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_isoforest import N_RANDOM, fit_predict, gb, second_choice, tree  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
FLAG_RATES = (0.02, 0.05, 0.10, 0.20, 0.30)
NOALC = [f for f in FEATURES if f != "alcohol"]
DETECTORS = ["pooled_all", "pooled_noalc", "class_noalc"]
FALLBACKS = ["to_middle", "step_in", "step_out", "second_choice", "best_fit", "swap_gb", "swap_gb_random"]


class Forest:
    """IsolationForest whose anomaly score is a percentile against its own training wines (0 normal, 1 anomalous)."""

    def __init__(self, X, seed):
        self.m = IsolationForest(n_estimators=300, random_state=seed).fit(X)
        self.ref = np.sort(-self.m.score_samples(X))

    def pct(self, X):
        return np.searchsorted(self.ref, -self.m.score_samples(X), side="right") / len(self.ref)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    Xn = train[NOALC].to_numpy()
    A = train[["alcohol"]].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            fs = seed * 10 + k
            yv = y[va]
            s_t, p_t, thr_t, mid_s = fit_predict(tree, A, y, tr, va, labels, fs)
            _, p_g, _, _ = fit_predict(gb, X, y, tr, va, labels, fs)
            base, wrong = qwk(yv, p_t), p_t != yv
            mid = apply_thresholds(np.array([mid_s]), thr_t, labels)[0]

            # class forests: percentile of every held-out wine under every class, shape (n_va, n_classes)
            cls = {c: Forest(Xn[tr][y[tr] == c], fs) for c in labels}
            pct_c = np.column_stack([cls[c].pct(Xn[va]) for c in labels])
            ci = np.searchsorted(labels, p_t)
            anom = {"pooled_all": Forest(X[tr], fs).pct(X[va]),
                    "pooled_noalc": Forest(Xn[tr], fs).pct(Xn[va]),
                    "class_noalc": pct_c[np.arange(len(va)), ci]}

            # best_fit: among the predicted class and its neighbours, the class whose forest finds the wine most normal
            cand = np.clip(ci[:, None] + np.array([-1, 0, 1]), 0, len(labels) - 1)
            best = labels[cand[np.arange(len(va)), np.take_along_axis(pct_c, cand, 1).argmin(1)]]
            alts = dict(to_middle=np.full_like(p_t, mid), step_in=p_t + np.sign(mid - p_t),
                        step_out=np.clip(p_t - np.sign(mid - p_t), labels[0], labels[-1]),
                        second_choice=second_choice(s_t, thr_t, labels), best_fit=best, swap_gb=p_g)
            rng = np.random.default_rng(fs)
            for det, a in anom.items():
                common = dict(seed=seed, fold=k, detector=det, qwk_tree=base, qwk_gb=qwk(yv, p_g),
                              auc_wrong=roc_auc_score(wrong, a), auc_off2=roc_auc_score(np.abs(p_t - yv) >= 2, a),
                              auc_rare=roc_auc_score(np.isin(yv, [3, 4, 8]), a))
                for q in FLAG_RATES:
                    f = a >= np.quantile(a, 1 - q)
                    r = dict(common, flag_rate=q, err_flagged=wrong[f].mean(), err_rest=wrong[~f].mean())
                    for name, alt in alts.items():
                        p = p_t.copy()
                        p[f] = alt[f]
                        r[f"d_{name}"] = qwk(yv, p) - base
                    r["changed_best_fit"] = (best[f] != p_t[f]).mean()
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
    folds.to_csv(RESULTS / "class_isoforest_folds.csv", index=False, float_format="%.6f")
    summ = []
    for (det, q), f in folds.groupby(["detector", "flag_rate"], sort=False):
        r = dict(detector=det, flag_rate=q, qwk_tree=f.qwk_tree.mean(), qwk_gb=f.qwk_gb.mean(),
                 auc_wrong=f.auc_wrong.mean(), auc_wrong_sd=f.auc_wrong.std(ddof=0), auc_off2=f.auc_off2.mean(),
                 auc_rare=f.auc_rare.mean(), err_flagged=f.err_flagged.mean(), err_rest=f.err_rest.mean(),
                 changed_best_fit=f.changed_best_fit.mean())
        for name in FALLBACKS:
            r[f"d_{name}"] = f[f"d_{name}"].mean()
            r[f"better_{name}"] = int((f[f"d_{name}"] > 0).sum())
            r[f"worse_{name}"] = int((f[f"d_{name}"] < 0).sum())
        d = f.d_swap_gb - f.d_swap_gb_random
        r["gate_minus_random"], r["gate_minus_random_sd"] = d.mean(), d.std(ddof=0)
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "class_isoforest_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_rows", 200):
        print(summ.set_index(["detector", "flag_rate"]).T.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
