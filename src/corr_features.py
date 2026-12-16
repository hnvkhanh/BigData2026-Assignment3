"""E66: simple feature engineering guided by correlation.

Do features built from the correlation structure of the 11 inputs add QWK? The derived features come from
`results/corr_features_corr.csv` (Pearson between features, Spearman with quality, on all of train):

    pairs   the five feature pairs with |Pearson| > 0.4 (free / total SO2 +0.71, volatile acidity / citric acid -0.66,
            fixed acidity / citric acid +0.61, citric acid / pH -0.45, fixed acidity / pH -0.41). For each pair:
            z_a + z_b, z_a - z_b (the pair's two principal directions) and a ratio with the zero-free member as
            denominator. 15 columns.
    chem    wine chemistry on the same correlated pairs: bound SO2 (total - free), free / total SO2, total acidity
            (fixed + volatile + citric), fixed / volatile acidity. 4 columns, also tested one at a time.
    target  pairwise products of the four features with the largest |Spearman| with quality (alcohol, total SO2,
            sulphates, residual sugar), and alcohol divided by the other three. 9 columns.
    prune   drop one feature of each pair with |Pearson| > 0.6, the member less correlated with quality: free SO2,
            volatile acidity, fixed acidity. Control: drop three random non-alcohol features (redrawn per seed).

Every added set has a control with each new column independently permuted: extra columns change LightGBM's
colsample_bytree draws (E15 Q3), so a set only counts if it beats its shuffled copy.

Models: `lgbm_reg` (LGBM_BASE, 800 trees) and a linear model that cannot build ratios or products itself (Ridge,
alpha 1, on standardised features + the three alcohol steps of E11).
Protocol (E15 Q3, so the numbers compare with the sugar/acid ratio test): 5-fold OOF scores on folds(y) (seed 42),
cut points fitted on the 4/5 training part of each StratifiedKFold(5, seed 2026) outer fold and scored on its 1/5.
6 seeds (model seed and shuffle seed).

--confirm re-runs the candidates (chem set, bound SO2, free / total SO2, their shuffles) on fresh splits: seeds 2029-2033,
each drawing its own OOF folds, outer folds and model seed (25 outer folds).

Writes results/corr_features_{corr,runs,summary}.csv; --confirm writes results/corr_features_confirm_{runs,summary}.csv.
Usage: python src/corr_features.py [--confirm]   (about 40 s / 30 s on 28 cores)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ROOT, STEP_NAMES, TARGET, alcohol_steps, apply_thresholds, fit_thresholds,  # noqa: E402
                    folds, load_data, qwk)

RESULTS = ROOT / "results"
SEEDS = [42, 0, 1, 2, 3, 4]
PAIR_R = 0.4    # |Pearson| for a correlated pair
PRUNE_R = 0.6   # |Pearson| for pruning one member of a pair
TOP_Q = 4       # features most correlated with quality, for the `target` set


def correlations(train):
    X = train[FEATURES]
    c = X.corr()
    sq = train[FEATURES + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET)
    rows = [dict(a=a, b=b, pearson=c.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]]
    pairs = pd.DataFrame(rows).sort_values("pearson", key=np.abs, ascending=False, ignore_index=True)
    pairs["spearman_q_a"] = pairs.a.map(sq)
    pairs["spearman_q_b"] = pairs.b.map(sq)
    return pairs, sq


def derived_sets(X, pairs, sq):
    """Return {set name: DataFrame of new columns}, built from the correlations on all of train."""
    z = (X - X.mean()) / X.std()
    pos = [f for f in FEATURES if (X[f] > 0).all()]
    out = {}

    cols = {}
    for a, b in pairs.loc[pairs.pearson.abs() > PAIR_R, ["a", "b"]].itertuples(index=False):
        cols[f"z({a}) + z({b})"] = z[a] + z[b]
        cols[f"z({a}) - z({b})"] = z[a] - z[b]
        num, den = (a, b) if b in pos else (b, a)
        cols[f"{num} / {den}"] = X[num] / X[den]
    out["pairs"] = pd.DataFrame(cols)

    out["chem"] = pd.DataFrame({
        "bound SO2": X["total sulfur dioxide"] - X["free sulfur dioxide"],
        "free / total SO2": X["free sulfur dioxide"] / X["total sulfur dioxide"],
        "total acidity": X["fixed acidity"] + X["volatile acidity"] + X["citric acid"],
        "fixed / volatile acidity": X["fixed acidity"] / X["volatile acidity"],
    })

    top = sq.abs().sort_values(ascending=False).index[:TOP_Q].tolist()
    cols = {f"{a} x {b}": X[a] * X[b] for i, a in enumerate(top) for b in top[i + 1:]}
    cols.update({f"alcohol / {b}": X["alcohol"] / X[b] for b in top if b != "alcohol"})
    out["target"] = pd.DataFrame(cols)
    return out, top


def prune_list(pairs, sq):
    drop = []
    for a, b in pairs.loc[pairs.pearson.abs() > PRUNE_R, ["a", "b"]].itertuples(index=False):
        d = a if abs(sq[a]) < abs(sq[b]) else b
        if d not in drop:
            drop.append(d)
    return drop


def shuffled(D, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.permutation(D[c].to_numpy()) for c in D}, index=D.index)


def variants(X, sets, drop, seed):
    """{name: design matrix} for one seed."""
    v = {"base": X}
    for name, D in sets.items():
        v[f"+{name}"] = pd.concat([X, D], axis=1)
        v[f"+{name} shuffled"] = pd.concat([X, shuffled(D, 1000 + seed)], axis=1)
    for c in sets["chem"]:
        v[f"+{c}"] = pd.concat([X, sets["chem"][[c]]], axis=1)
        v[f"+{c} shuffled"] = pd.concat([X, shuffled(sets["chem"][[c]], 2000 + seed)], axis=1)
    v["prune"] = X.drop(columns=drop)
    rnd = np.random.default_rng(3000 + seed).choice([f for f in FEATURES if f != "alcohol"], len(drop), replace=False)
    v["prune random (control)"] = X.drop(columns=list(rnd))
    return v


def make_model(kind, seed):
    if kind == "lgbm":
        return LGBMRegressor(n_estimators=800, **(LGBM_BASE | {"random_state": seed, "n_jobs": 1, "verbose": -1}))
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def design(kind, D):
    if kind == "linear":
        D = D.copy()
        D[STEP_NAMES] = alcohol_steps(D) if "alcohol" in D else 0.0
    return D


def run(kind, seed, name, D, y, labels, base_folds, outer):
    D = design(kind, D)
    score = np.zeros(len(y))
    for tr, va in base_folds:
        score[va] = make_model(kind, seed).fit(D.iloc[tr], y[tr]).predict(D.iloc[va])
    q = [qwk(y[va], apply_thresholds(score[va], fit_thresholds(y[tr], score[tr], labels), labels)) for tr, va in outer]
    return dict(model=kind, variant=name, seed=seed, qwk=float(np.mean(q)), **{f"fold{i}": v for i, v in enumerate(q)})


def summarise(runs):
    rows = []
    fold_cols = [c for c in runs if c.startswith("fold")]
    for kind, g in runs.groupby("model", sort=False):
        base = g[g.variant == "base"].set_index("seed")
        for name, h in g.groupby("variant", sort=False):
            h = h.set_index("seed")
            d = h["qwk"] - base["qwk"]
            fd = (h[fold_cols] - base[fold_cols]).to_numpy().ravel()
            rows.append(dict(model=kind, variant=name, qwk=h["qwk"].mean(), vs_base=d.mean(), vs_base_sd=d.std(),
                             folds_better=int((fd > 1e-12).sum()), folds_worse=int((fd < -1e-12).sum())))
    s = pd.DataFrame(rows)
    # gain beyond the shuffled control (for `prune`: beyond dropping random features), per model
    for kind in s.model.unique():
        m = s.model == kind
        sub = s[m].set_index("variant")["qwk"]
        s.loc[m, "vs_shuffled"] = s.loc[m, "variant"].map(
            lambda v: sub[v] - sub[f"{v} shuffled"] if f"{v} shuffled" in sub else
            (sub[v] - sub["prune random (control)"] if v == "prune" else np.nan))
    return s


CONFIRM_SEEDS = [2029, 2030, 2031, 2032, 2033]
CONFIRM_VARIANTS = ["base", "+chem", "+chem shuffled", "+bound SO2", "+bound SO2 shuffled", "+free / total SO2",
                    "+free / total SO2 shuffled"]


def confirm(X, y, labels, sets, drop):
    """The main grid reuses one OOF split and one outer split. Re-check its candidates on fresh splits: per seed s,
    OOF folds and outer folds are both drawn with seed s, and the model seed is s too."""
    jobs = []
    for seed in CONFIRM_SEEDS:
        base_folds = folds(y, seed=seed)
        outer = list(StratifiedKFold(5, shuffle=True, random_state=seed + 100).split(X, y))
        v = variants(X, sets, drop, seed)
        jobs += [(k, seed, n, v[n], base_folds, outer) for n in CONFIRM_VARIANTS for k in ("lgbm", "linear")]
    out = Parallel(n_jobs=-1)(delayed(run)(k, s, n, D, y, labels, bf, o) for k, s, n, D, bf, o in jobs)
    runs = pd.DataFrame(out)
    runs.to_csv(RESULTS / "corr_features_confirm_runs.csv", index=False)
    summ = summarise(runs)
    summ.to_csv(RESULTS / "corr_features_confirm_summary.csv", index=False)
    return summ


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    pairs, sq = correlations(train)
    RESULTS.mkdir(exist_ok=True)
    pairs.to_csv(RESULTS / "corr_features_corr.csv", index=False)
    sets, top = derived_sets(X, pairs, sq)
    drop = prune_list(pairs, sq)
    print("top features by |Spearman| with quality:", top)
    print("pruned:", drop)
    for n, D in sets.items():
        print(f"{n}: {list(D.columns)}")

    if "--confirm" in sys.argv:
        summ = confirm(X, y, labels, sets, drop)
        with pd.option_context("display.width", 200):
            print(summ.round(4).to_string(index=False))
        print(f"done in {time.time() - t0:.0f}s")
        return

    base_folds = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    jobs = [(kind, seed, name, D) for seed in SEEDS for name, D in variants(X, sets, drop, seed).items()
            for kind in ("lgbm", "linear")]
    print(f"{len(jobs)} runs")
    out = Parallel(n_jobs=-1)(delayed(run)(k, s, n, D, y, labels, base_folds, outer) for k, s, n, D in jobs)
    runs = pd.DataFrame(out)
    runs.to_csv(RESULTS / "corr_features_runs.csv", index=False)
    summ = summarise(runs)
    summ.to_csv(RESULTS / "corr_features_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summ.round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
