"""E53: where the alcohol tree (S5) loses QWK, and whether the costly mistakes can be told apart.

Three parts, all on train:
    cost        S5's pipeline (depth-3 tree on alcohol, min leaf 100; cut points by fit_thresholds_cd on 5-fold OOF
                scores, seed 42) gives OOF predictions. QWK's disagreement term is the sum of (true - predicted)^2,
                so each wine's cost is its squared distance. Cost shares by confusion cell, alcohol zone, true class
                and distance, and "QWK if fixed": the OOF QWK with that group's wines set to their true class (an
                oracle bound; the expected-agreement term moves too, so the gains do not add up).
    classes_34  is there an alcohol zone for classes 3 and 4? Their share per alcohol bin, and 3+4 vs 5+6 per zone
                (E50 zones), feature by feature.
    far         the 4-class misses: true 3 where S5 predicts 7, true 4 where it predicts 8, and pooled 3+4 vs 7+8 at
                alcohol >= 10.95 %, feature by feature, plus a logistic regression on the 10 non-alcohol features.
Feature tests: in-sample AUC (higher class positive), standardised mean difference, Mann-Whitney p, and the chance
level: the 95th percentile over 1,000 label shuffles of the largest |AUC - 0.5| among the 11 features.

Usage:  .venv/Scripts/python src/tree_error_analysis.py      (under a minute)
Writes results/tree_error_{cells,zones,classes,distance,bins_34,features}.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_zone_chem import NOALC, zone_of  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
ZONE_CUTS = [0, 9.975, 10.95, 11.95, 12.65, 20]
ZONE_NAMES = ["<9.975 (pred 5)", "9.975-10.95 (pred 6)", "10.95-11.95 (pred 7)", "11.95-12.65 (pred 8)",
              ">=12.65 (pred 7)"]


def s5_oof(d, y, labels):
    s = np.zeros(len(y))
    A = d[["alcohol"]]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(A, y):
        s[b] = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42).fit(A.iloc[a], y[a]) \
            .predict(A.iloc[b])
    return apply_thresholds(s, fit_thresholds_cd(y, s, labels), labels)


def feature_test(name, d, mask, bad, good, rng):
    s = d[mask & d[TARGET].isin(bad + good).to_numpy()]
    t = s[TARGET].isin(good).to_numpy().astype(int)
    X = s[FEATURES].to_numpy()
    R = np.apply_along_axis(rankdata, 0, X)
    n1, n0 = t.sum(), len(t) - t.sum()

    def auc(tt):
        return (R[tt == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)

    chance = np.quantile([np.abs(auc(rng.permutation(t)) - 0.5).max() for _ in range(1000)], 0.95)
    a = auc(t)
    smd = (X[t == 1].mean(0) - X[t == 0].mean(0)) / np.sqrt((X[t == 1].var(0) + X[t == 0].var(0)) / 2)
    k = min(5, n0, n1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    p = cross_val_predict(lr, s[NOALC].to_numpy(), t, cv=StratifiedKFold(k, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    lr_auc = roc_auc_score(t, p)
    return [dict(comparison=name, feature=f, n_bad=int(n0), n_good=int(n1), mean_bad=X[t == 0, j].mean(),
                 mean_good=X[t == 1, j].mean(), smd=smd[j], auc_good=a[j],
                 p=mannwhitneyu(X[t == 1, j], X[t == 0, j]).pvalue, chance_dev=chance,
                 beyond_chance=bool(abs(a[j] - 0.5) > chance), logistic_cv_auc_10=lr_auc)
            for j, f in enumerate(FEATURES)]


def main():
    d = load_data()[0]
    y = d[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    p = s5_oof(d, y, labels)
    base = qwk(y, p)
    w = (y - p) ** 2
    print(f"S5 pipeline OOF QWK {base:.4f}, total weighted error {w.sum()}")

    def fixed(m):
        q = p.copy()
        q[m] = y[m]
        return qwk(y, q) - base

    def row(m, **kw):
        return dict(**kw, wines=int(m.sum()), wrong=(p[m] != y[m]).mean(), cost_share=w[m].sum() / w.sum(),
                    cost_per_wine=w[m].mean(), qwk_if_fixed=fixed(m))

    cells = pd.DataFrame([row((y == t) & (p == c), true=t, pred=c, distance=abs(t - c))
                          for t in labels for c in np.unique(p) if t != c and ((y == t) & (p == c)).any()])
    cells = cells.sort_values("cost_share", ascending=False)
    zb = pd.cut(d.alcohol, ZONE_CUTS, labels=ZONE_NAMES, right=False).to_numpy()
    zones = pd.DataFrame([row(zb == z, zone=z) for z in ZONE_NAMES])
    classes = pd.DataFrame([row(y == t, true=t) for t in labels])
    dist = pd.DataFrame([row(np.abs(y - p) == k, distance=k) for k in range(1, 5)])

    d34 = d.assign(low=y <= 4)
    bins = pd.cut(d.alcohol, [0, 9.2, 9.5, 9.8, 10, 10.5, 11, 11.5, 12, 12.65, 20])
    bins_34 = d34.groupby(bins, observed=True).agg(wines=("low", "size"), share_34=("low", "mean")).reset_index()
    bins_34["alcohol"] = bins_34.alcohol.astype(str)

    rng = np.random.default_rng(0)
    z = zone_of(d.alcohol.to_numpy())
    allm = np.ones(len(d), bool)
    s5_class = np.select([d.alcohol < 9.975, d.alcohol < 10.95, d.alcohol < 11.95, d.alcohol < 12.65], [5, 6, 7, 8], 7)
    feats = []
    for name, m in (("3+4 vs 5+6, all", allm), ("3+4 vs 5+6, z56", z == "z56"), ("3+4 vs 5+6, z10", z == "z10"),
                    ("3+4 vs 5+6, z67", z == "z67")):
        feats += feature_test(name, d, m, [3, 4], [5, 6], rng)
    feats += feature_test("3 vs 7, S5 predicts 7", d, s5_class == 7, [3], [7], rng)
    feats += feature_test("4 vs 8, S5 predicts 8", d, s5_class == 8, [4], [8], rng)
    feats += feature_test("3+4 vs 7+8, alcohol >= 10.95", d, (d.alcohol >= 10.95).to_numpy(), [3, 4], [7, 8], rng)
    feats = pd.DataFrame(feats)

    for name, df in dict(cells=cells, zones=zones, classes=classes, distance=dist, bins_34=bins_34,
                         features=feats).items():
        df.to_csv(RESULTS / f"tree_error_{name}.csv", index=False, float_format="%.6f")
    fmt = dict(index=False, float_format=lambda v: f"{v:.4f}")
    print("\nby cell\n", cells.head(12).to_string(**fmt), "\n\nby zone\n", zones.to_string(**fmt),
          "\n\nby class\n", classes.to_string(**fmt), "\n\nby distance\n", dist.to_string(**fmt),
          "\n\nshare of 3+4 by alcohol\n", bins_34.to_string(**fmt))
    top = feats.assign(dev=(feats.auc_good - 0.5).abs()).sort_values("dev", ascending=False).groupby("comparison",
                                                                                                    sort=False).head(3)
    print("\nfeature tests (top 3 per comparison)\n",
          top[["comparison", "feature", "n_bad", "n_good", "mean_bad", "mean_good", "smd", "auc_good", "chance_dev",
               "beyond_chance", "logistic_cv_auc_10"]].to_string(**fmt))


if __name__ == "__main__":
    main()
