"""E58: a random forest in which every tree sees ONE feature.

Three trees see alcohol only. The other trees each see a single one of the nine next-most-important features by
TreeSHAP share (total SO2, sulphates, free SO2, fixed acidity, chlorides, citric acid, volatile acidity, pH,
density; residual sugar, 0.5 %, is left out). The forest score is the mean of the trees' predictions; QWK cut
points turn it into a class. Each tree is a depth-3, min-leaf-100 regression tree (S5's settings) fitted on a
bootstrap sample.

Protocol: outer 5-fold StratifiedKFold (seed 2026). In each outer training part the cut points are fitted on 4-fold
inner OOF scores of the same forest, then the forest is refitted on the whole part and scores the held-out fold.

Variants (n_alc alcohol trees + the other trees):
    alc3            3 alcohol trees only (control)
    alc3+9          3 alcohol + 1 tree per other feature (9)            = 12 trees
    alc3+27         3 alcohol + 3 trees per other feature (27)          = 30 trees
    alc3+9rand      3 alcohol + 9 trees, each on a randomly drawn feature of the nine
    alc9+9          9 alcohol + 1 tree per other feature (alcohol weighted 50 %)
    others9         the nine one-feature trees, no alcohol (control)
    S5 tree         the depth-3 alcohol tree, one tree on all rows (reference)

Usage:  .venv/Scripts/python src/feature_forest.py
Writes results/feature_forest.csv and results/feature_forest_folds.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk)  # noqa: E402

RESULTS = ROOT / "results"
OTHERS = ["total sulfur dioxide", "sulphates", "free sulfur dioxide", "fixed acidity", "chlorides",
          "citric acid", "volatile acidity", "pH", "density"]
DEPTH, MIN_LEAF = 3, 100
OUTER_SEED, OUTER_SPLITS, INNER_SPLITS = 2026, 5, 4


def plan(n_alc, per_other, rand_n=None, rng=None, with_alc=True):
    """List of feature names, one per tree."""
    feats = ["alcohol"] * n_alc if with_alc else []
    if rand_n:
        feats += list(rng.choice(OTHERS, rand_n))
    else:
        feats += OTHERS * per_other
    return feats


class FeatureForest:
    def __init__(self, feats, seed):
        self.feats, self.seed = feats, seed

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        self.trees = []
        for f in self.feats:
            idx = rng.randint(0, len(y), len(y))
            t = DecisionTreeRegressor(max_depth=DEPTH, min_samples_leaf=MIN_LEAF, random_state=int(rng.randint(1 << 30)))
            self.trees.append((f, t.fit(X.iloc[idx][[f]], y[idx])))
        return self

    def predict(self, X):
        return np.mean([t.predict(X[[f]]) for f, t in self.trees], axis=0)


def inner_oof(X, y, make, seed):
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(X, y):
        s[va] = make().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return s


def main():
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.arange(3, 9)
    seeds = [0, 1, 2]
    variants = {
        "alc3 (control)": lambda s: plan(3, 0),
        "alc3 + 9 (1 per feature)": lambda s: plan(3, 1),
        "alc3 + 27 (3 per feature)": lambda s: plan(3, 3),
        "alc3 + 9 random features": lambda s: plan(3, 0, 9, np.random.RandomState(100 + s)),
        "alc9 + 9 (alcohol 50 %)": lambda s: plan(9, 1),
        "9 one-feature trees, no alcohol": lambda s: plan(0, 1),
        "S5-style single alcohol tree": lambda s: plan(1, 0),
    }
    outer = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED).split(X, y))
    rows, fold_rows = [], []
    for name, fn in variants.items():
        t0 = time.time()
        per_seed = []
        for s in seeds:
            feats = fn(s)
            if name.startswith("S5"):
                make = lambda f=feats, s=s: _Single(f, s)
            else:
                make = lambda f=feats, s=s: FeatureForest(f, s)
            qs = []
            for k, (tr, te) in enumerate(outer):
                Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
                sc = inner_oof(Xtr, ytr, make, 7 + s)
                thr = fit_thresholds_cd(ytr, sc, labels)
                pred = make().fit(Xtr, ytr).predict(X.iloc[te])
                q = qwk(y[te], apply_thresholds(pred, thr, labels))
                qs.append(q)
                fold_rows.append(dict(variant=name, seed=s, fold=k, qwk=q))
            per_seed.append(np.mean(qs))
        rows.append(dict(variant=name, trees=len(fn(0)), qwk_mean=np.mean(per_seed), qwk_seed_sd=np.std(per_seed),
                         **{f"seed{s}": v for s, v in zip(seeds, per_seed)}))
        print(f"{name:36s} trees={len(fn(0)):2d}  QWK {np.mean(per_seed):.4f} (seed sd {np.std(per_seed):.4f})  "
              f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "feature_forest.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "feature_forest_folds.csv", index=False)


class _Single(FeatureForest):
    """One tree on alcohol, fitted on all rows (no bootstrap): the S5 recipe, as a reference."""
    def fit(self, X, y):
        self.trees = [("alcohol", DecisionTreeRegressor(max_depth=DEPTH, min_samples_leaf=MIN_LEAF,
                                                        random_state=42).fit(X[["alcohol"]], y))]
        return self


if __name__ == "__main__":
    main()
