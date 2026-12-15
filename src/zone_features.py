"""E51: is there anything in the features that separates the confused classes inside the alcohol tree's zones?

E50 found that one LightGBM on all ten non-alcohol features, trained per zone, separates the confused classes at AUC
0.53-0.55. This looks feature by feature, and at pairs of features, so a single useful feature cannot hide in the
noise of the other nine.

Zones (src/alcohol_zone_chem.py) and the pairs of classes they confuse:
    z56   alcohol < 9.975          5 vs 6
    z10   9.975-10.95              5 vs 6, 6 vs 7
    z67   10.95-11.95              6 vs 7
    z78   11.95-12.65              7 vs 8, 6 vs 7
    all   every wine (reference: what the features do when alcohol is not held fixed)

For each zone and pair, on the wines of those two classes:
    auc_raw         in-sample AUC of the raw feature (higher class = positive); 0.5 = no separation, monotone only
    p_holm          Mann-Whitney p-value, Holm-corrected over the 11 features of that zone and pair
    smd             standardised mean difference (higher class minus lower, in pooled SDs)
    auc_cv          5-fold CV AUC of a small LightGBM classifier on the feature alone (allows non-monotone shapes)
    perm_max_dev    95th percentile, over 1,000 label shuffles, of the largest |auc_raw - 0.5| among the 11 features:
                    a feature beyond this separates the pair better than the best of 11 noise features would
Also the CV AUC of every pair of the 10 non-alcohol features, of all 10 together, and of all 11, plus the best pair
on shuffled labels (what "best of 45" reaches by chance). Alcohol inside the zone is kept as a reference row.

Usage:  .venv/Scripts/python src/zone_features.py     (a few minutes)
Writes results/zone_features_{single,pairs,summary}.csv.
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_zone_chem import NOALC, zone_of  # noqa: E402
from common import FEATURES, ROOT, TARGET, load_data  # noqa: E402

RESULTS = ROOT / "results"
CASES = [("z56", 5, 6), ("z10", 5, 6), ("z10", 6, 7), ("z67", 6, 7), ("z78", 7, 8), ("z78", 6, 7),
         ("all", 5, 6), ("all", 6, 7), ("all", 7, 8)]
N_PERM = 1000


def clf():
    return LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=30, subsample=0.8,
                          subsample_freq=1, reg_lambda=5.0, random_state=42, verbose=-1)


def cv_auc(X, t, seed=0):
    """Mean and SD over 5 stratified folds of the held-out AUC."""
    aucs = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, t):
        aucs.append(roc_auc_score(t[b], clf().fit(X[a], t[a]).predict_proba(X[b])[:, 1]))
    return np.mean(aucs), np.std(aucs)


def rank_auc(R, t):
    """AUC of each column of the rank matrix R for binary t (Mann-Whitney U / n1 n0), vectorised."""
    n1 = t.sum()
    n0 = len(t) - n1
    return (R[t == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def holm(p):
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def main():
    t0 = time.time()
    train, _ = load_data()
    zone = zone_of(train["alcohol"].to_numpy())
    rng = np.random.default_rng(2026)
    single, pairs, summ = [], [], []

    for zname, lo, hi in CASES:
        m = (np.ones(len(train), bool) if zname == "all" else zone == zname) & train[TARGET].isin([lo, hi]).to_numpy()
        d = train.loc[m]
        t = (d[TARGET].to_numpy() == hi).astype(int)
        X = d[FEATURES].to_numpy()
        allq = train.loc[np.ones(len(train), bool) if zname == "all" else zone == zname]

        R = np.apply_along_axis(rankdata, 0, X)
        auc = rank_auc(R, t)
        perm = np.array([np.abs(rank_auc(R, rng.permutation(t)) - 0.5).max() for _ in range(N_PERM)])
        thr = np.quantile(perm, 0.95)
        p = np.array([mannwhitneyu(X[t == 1, j], X[t == 0, j]).pvalue for j in range(len(FEATURES))])
        ph = holm(p)
        sd = np.sqrt((X[t == 1].var(0, ddof=1) + X[t == 0].var(0, ddof=1)) / 2)
        smd = (X[t == 1].mean(0) - X[t == 0].mean(0)) / sd
        for j, f in enumerate(FEATURES):
            mu, s = cv_auc(X[:, [j]], t)
            single.append(dict(zone=zname, pair=f"{lo}v{hi}", feature=f, n_lo=int((t == 0).sum()),
                               n_hi=int(t.sum()), mean_lo=X[t == 0, j].mean(), mean_hi=X[t == 1, j].mean(), smd=smd[j],
                               auc_raw=auc[j], p_holm=ph[j], auc_cv=mu, auc_cv_sd=s, perm_max_dev=thr,
                               beyond_perm=bool(abs(auc[j] - 0.5) > thr),
                               spearman_zone=spearmanr(allq[f], allq[TARGET])[0]))

        ci = [FEATURES.index(f) for f in NOALC]
        tp = rng.permutation(t)
        best_null = 0.0
        for f1, f2 in combinations(NOALC, 2):
            cols = [FEATURES.index(f1), FEATURES.index(f2)]
            mu, s = cv_auc(X[:, cols], t)
            pairs.append(dict(zone=zname, pair=f"{lo}v{hi}", f1=f1, f2=f2, auc_cv=mu, auc_cv_sd=s))
            best_null = max(best_null, cv_auc(X[:, cols], tp)[0])
        c10, c10s = cv_auc(X[:, ci], t)
        c11, c11s = cv_auc(X, t)
        sz = pd.DataFrame(single)
        sz = sz[(sz.zone == zname) & (sz.pair == f"{lo}v{hi}") & (sz.feature != "alcohol")]
        pz = pd.DataFrame(pairs)
        pz = pz[(pz.zone == zname) & (pz.pair == f"{lo}v{hi}")].sort_values("auc_cv")
        bs, bp = sz.loc[sz.auc_cv.idxmax()], pz.iloc[-1]
        summ.append(dict(zone=zname, pair=f"{lo}v{hi}", n_lo=int((t == 0).sum()), n_hi=int(t.sum()),
                         alcohol_auc_cv=pd.DataFrame(single).query("zone == @zname and feature == 'alcohol'")
                         .query("pair == @lo.__str__() + 'v' + @hi.__str__()").auc_cv.iloc[0],
                         best_single=bs.feature, best_single_auc_cv=bs.auc_cv, best_single_auc_raw=bs.auc_raw,
                         n_beyond_perm=int(sz.beyond_perm.sum()), n_holm_05=int((sz.p_holm < 0.05).sum()),
                         best_pair=f"{bp.f1} + {bp.f2}", best_pair_auc_cv=bp.auc_cv, best_pair_null=best_null,
                         chem10_auc_cv=c10, chem10_auc_cv_sd=c10s, all11_auc_cv=c11, all11_auc_cv_sd=c11s))
        print(f"  {zname} {lo}v{hi}: n={len(t)} best single {bs.feature} {bs.auc_cv:.3f}, best pair "
              f"{bp.auc_cv:.3f} (null {best_null:.3f}), chem10 {c10:.3f}, all11 {c11:.3f} ({time.time() - t0:.0f}s)",
              flush=True)

    single, pairs, summ = pd.DataFrame(single), pd.DataFrame(pairs), pd.DataFrame(summ)
    single.to_csv(RESULTS / "zone_features_single.csv", index=False, float_format="%.6f")
    pairs.to_csv(RESULTS / "zone_features_pairs.csv", index=False, float_format="%.6f")
    summ.to_csv(RESULTS / "zone_features_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        piv = single.pivot_table(index="feature", columns=["zone", "pair"], values="auc_raw", sort=False)
        print("\nin-sample AUC (raw feature, higher class positive)\n", piv.to_string(float_format=lambda v: f"{v:.3f}"))
        piv = single.pivot_table(index="feature", columns=["zone", "pair"], values="auc_cv", sort=False)
        print("\nCV AUC (feature alone)\n", piv.to_string(float_format=lambda v: f"{v:.3f}"))
        print("\nfeatures beyond the shuffle threshold or Holm p < 0.05\n",
              single[single.beyond_perm | (single.p_holm < 0.05)][["zone", "pair", "feature", "mean_lo", "mean_hi",
                                                                    "smd", "auc_raw", "p_holm", "auc_cv"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
