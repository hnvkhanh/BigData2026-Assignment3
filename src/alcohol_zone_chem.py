"""E50: inside the alcohol zones where the alcohol tree is confused, re-predict from the chemistry without alcohol.

The E34 alcohol tree gives every wine in a leaf the same class, so the class mix of a leaf is its error. Leaves with
neighbouring E34 behaviour are merged into five zones (boundaries from results/alcohol_tree_leaves.csv):
    z56     alcohol < 9.975            predicted 5; 35 % are class 6           (5 vs 6)
    z10     9.975 <= alcohol < 10.95   predicted 6; 31 % are 5, 12 % are 7     (5 / 6 / 7)
    z67     10.95 <= alcohol < 11.95   predicted 7; 46 % are class 6           (6 vs 7)
    z78     11.95 <= alcohol < 12.65   predicted 8; 55 % are 7, 4 % are 8      (7 vs 8)
    zhigh   alcohol >= 12.65           predicted 7; 189 wines
Each zone gets its own LightGBM regression (LGBM_BASE, 800 trees) on the 10 features without alcohol, trained only on
that zone's training wines. Its score replaces the tree's leaf mean for the zone's wines; both are on the quality
scale, so one set of QWK cut points (refitted per variant on inner OOF scores) maps the hybrid score to classes.

Variants (which zones are re-predicted): tree (none), each zone alone, `confused` (z56 + z67 + z78) and `all`.
Controls `z78_const` and `confused_const` put the zone's training mean in place of the chemistry model: any gain they
share is from re-scoring the zone and refitting the cut points, not from the chemistry. `z78_shuffled` keeps the zone
model's scores but permutes them among the zone's wines: same spread, no link to the wine's chemistry.
References: lgbm_all (11 features), chem_global (one LightGBM on the 10 features, no zones).

Per-zone diagnostics on the held-out wines: accuracy of the tree and the hybrid inside the zone, Spearman of the zone
model's score with quality, and the AUC of that score for the zone's two confused classes (e.g. 6 vs 5 in z56).

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; cut points from 4-fold inner OOF scores.
The zone boundaries come from the E34 tree fitted on all of train; they are alcohol cut points only, no labels of the
held-out wines enter the zone models.

Usage:  .venv/Scripts/python src/alcohol_zone_chem.py [--submit]
Writes results/alcohol_zone_chem_{folds,zones,summary}.csv; with --submit also submissions/alcohol_zone_chem_<v>.csv
for the best variant (fitted on all of train).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ID, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk,  # noqa: E402
                    write_submission)

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
NOALC = [f for f in FEATURES if f != "alcohol"]
ZONES = {"z56": (-np.inf, 9.975), "z10": (9.975, 10.95), "z67": (10.95, 11.95), "z78": (11.95, 12.65),
         "zhigh": (12.65, np.inf)}
PAIRS = {"z56": (5, 6), "z10": (5, 6), "z67": (6, 7), "z78": (7, 8), "zhigh": (6, 7)}  # the zone's confused pair
VARIANTS = {"tree": [], **{z: [z] for z in ZONES}, "confused": ["z56", "z67", "z78"], "all": list(ZONES),
            # controls: the zone's training mean instead of the chemistry model (what re-scoring alone does)
            "z78_const": ["z78_const"], "z78_shuffled": ["z78_shuffled"], "confused_const": ["z56_const", "z67_const", "z78_const"]}


def lgbm():
    return LGBMRegressor(n_estimators=800, **LGBM_BASE)


def tree():
    return DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)  # E34 final tree


def zone_of(alc):
    out = np.empty(len(alc), dtype=object)
    for z, (lo, hi) in ZONES.items():
        out[(alc >= lo) & (alc < hi)] = z
    return out


def scores(Xn, A, z, y, a, b):
    """Scores of wines b from models fitted on wines a: tree, every zone model, and the global references."""
    s = {"tree": tree().fit(A[a], y[a]).predict(A[b])}
    for name in ZONES:
        za, zb = a[z[a] == name], z[b] == name
        s[name] = np.full(len(b), np.nan)
        if zb.any():
            s[name][zb] = lgbm().fit(Xn[za], y[za]).predict(Xn[b][zb])
        s[f"{name}_const"] = np.full(len(b), y[za].mean())
        s[f"{name}_shuffled"] = s[name].copy()
        s[f"{name}_shuffled"][zb] = np.random.default_rng(len(a) + len(b)).permutation(s[name][zb])
    return s


def hybrid(s, z_b, zones):
    h = s["tree"].copy()
    for name in zones:
        m = z_b == name.removesuffix("_const").removesuffix("_shuffled")
        h[m] = s[name][m]
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    train, test = load_data()
    X, y = train[FEATURES].to_numpy(), train[TARGET].to_numpy()
    Xn, A = train[NOALC].to_numpy(), train[["alcohol"]].to_numpy()
    z = zone_of(A[:, 0])
    labels = np.sort(np.unique(y))

    rows, zrows = [], []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            fs = seed * 10 + k
            ytr, yv, zv = y[tr], y[va], z[va]
            inner = {v: np.zeros(len(tr)) for v in VARIANTS}
            for a, b in StratifiedKFold(4, shuffle=True, random_state=fs).split(tr, ytr):
                s = scores(Xn, A, z, y, tr[a], tr[b])
                for v, zs in VARIANTS.items():
                    inner[v][b] = hybrid(s, z[tr[b]], zs)
            s = scores(Xn, A, z, y, tr, va)
            r = dict(seed=seed, fold=k)
            preds = {}
            for v, zs in VARIANTS.items():
                thr = fit_thresholds(ytr, inner[v], labels)
                preds[v] = apply_thresholds(hybrid(s, zv, zs), thr, labels)
                r[f"qwk_{v}"] = qwk(yv, preds[v])
            for name, cols in (("lgbm_all", X), ("chem_global", Xn)):
                si = np.zeros(len(tr))
                for a, b in StratifiedKFold(4, shuffle=True, random_state=fs).split(tr, ytr):
                    si[b] = lgbm().fit(cols[tr[a]], ytr[a]).predict(cols[tr[b]])
                thr = fit_thresholds(ytr, si, labels)
                r[f"qwk_{name}"] = qwk(yv, apply_thresholds(lgbm().fit(cols[tr], ytr).predict(cols[va]), thr, labels))
            rows.append(r)

            for name in ZONES:
                m = zv == name
                lo, hi = PAIRS[name]
                pm = m & np.isin(yv, [lo, hi])
                zrows.append(dict(
                    seed=seed, fold=k, zone=name, wines=int(m.sum()),
                    acc_tree=(preds["tree"][m] == yv[m]).mean(), acc_hybrid=(preds[name][m] == yv[m]).mean(),
                    mae_tree=np.abs(preds["tree"][m] - yv[m]).mean(), mae_hybrid=np.abs(preds[name][m] - yv[m]).mean(),
                    spearman=spearmanr(s[name][m], yv[m])[0] if np.ptp(s[name][m]) > 0 else np.nan, pair=f"{lo}v{hi}",
                    auc_pair=roc_auc_score(yv[pm] == hi, s[name][pm]) if len(np.unique(yv[pm])) == 2 else np.nan))
            print(f"  seed {seed} fold {k}: tree {r['qwk_tree']:.4f} confused {r['qwk_confused']:.4f} "
                  f"all {r['qwk_all']:.4f} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_zone_chem_folds.csv", index=False, float_format="%.6f")
    zones = pd.DataFrame(zrows)
    zones.to_csv(RESULTS / "alcohol_zone_chem_zones.csv", index=False, float_format="%.6f")

    summ = []
    for v in [*VARIANTS, "lgbm_all", "chem_global"]:
        d = folds[f"qwk_{v}"] - folds.qwk_tree
        summ.append(dict(variant=v, qwk=folds[f"qwk_{v}"].mean(), qwk_sd=folds[f"qwk_{v}"].std(ddof=0),
                         minus_tree=d.mean(), minus_tree_sd=d.std(ddof=0), better=int((d > 0).sum()),
                         worse=int((d < 0).sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "alcohol_zone_chem_summary.csv", index=False, float_format="%.6f")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(zones.groupby("zone", sort=False).mean(numeric_only=True).drop(columns=["seed", "fold"])
          .to_string(float_format=lambda v: f"{v:.4f}"))

    if args.submit:
        best = summ[summ.variant.isin(VARIANTS) & (summ.variant != "tree") & ~summ.variant.str.contains("_const|_shuffled")].sort_values("qwk").variant.iloc[-1]
        idx = np.arange(len(y))
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(idx, y):
            oof[b] = hybrid(scores(Xn, A, z, y, a, b), z[b], VARIANTS[best])
        thr = fit_thresholds(y, oof, labels)
        Xall_n = np.vstack([Xn, test[NOALC].to_numpy()])
        Aall = np.vstack([A, test[["alcohol"]].to_numpy()])
        zall = zone_of(Aall[:, 0])
        yall = np.concatenate([y, np.zeros(len(test), dtype=int)])
        te = np.arange(len(y), len(yall))
        p = apply_thresholds(hybrid(scores(Xall_n, Aall, zall, yall, idx, te), zall[te], VARIANTS[best]), thr, labels)
        print("wrote", write_submission(test[ID], p, f"alcohol_zone_chem_{best}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
