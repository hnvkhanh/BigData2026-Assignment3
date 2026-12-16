"""E59: seed bagging of the decision tree on alcohol.

Bag N regression trees on alcohol only, each fitted on its own bootstrap sample (own seed), and average them.
A single tree is deterministic, so the seed only matters through the bootstrap. Question: does averaging many
alcohol trees beat the single S5 tree, and how many distinct steps does the bagged score have?

Protocol as in E58: outer 5-fold StratifiedKFold (seed 2026); cut points fitted on 4-fold inner OOF scores of the
same bagged model inside each outer training part (fit_thresholds_cd). Mean over 3 bagging seeds.
Grid: tree (depth, min leaf) in {(3,100) = S5, (4,50), (6,50), (6,100)} x N in {1, 3, 10, 30, 100}.
N = 1 with no bootstrap is the S5 recipe.

Usage:  .venv/Scripts/python src/alcohol_bagging.py [--submit]
--submit writes submissions/alcohol_tree_bagged.csv (100 trees, depth 3, min leaf 100) instead of running the grid.
Writes results/alcohol_bagging.csv and results/alcohol_bagging_folds.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEED, OUTER_SPLITS, INNER_SPLITS = 2026, 5, 4


class BagAlcohol:
    def __init__(self, n, depth, leaf, seed, boot=True):
        self.n, self.depth, self.leaf, self.seed, self.boot = n, depth, leaf, seed, boot

    def fit(self, x, y):
        rng = np.random.RandomState(self.seed)
        self.trees = []
        for _ in range(self.n):
            idx = rng.randint(0, len(y), len(y)) if self.boot else np.arange(len(y))
            self.trees.append(DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.leaf,
                                                    random_state=0).fit(x[idx], y[idx]))
        return self

    def predict(self, x):
        return np.mean([t.predict(x) for t in self.trees], axis=0)


def inner_oof(x, y, make, seed):
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed).split(x, y):
        s[va] = make().fit(x[tr], y[tr]).predict(x[va])
    return s


def main():
    train, _ = load_data()
    x, y = train[["alcohol"]].to_numpy(), train[TARGET].to_numpy()
    labels = np.arange(3, 9)
    outer = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED).split(x, y))
    seeds = [0, 1, 2]
    rows, fold_rows = [], []
    for depth, leaf in [(3, 100), (4, 50), (6, 50), (6, 100)]:
        for n in [1, 3, 10, 30, 100]:
            t0 = time.time()
            per_seed, steps = [], []
            for s in seeds:
                make = lambda s=s: BagAlcohol(n, depth, leaf, s)
                qs = []
                for k, (tr, te) in enumerate(outer):
                    sc = inner_oof(x[tr], y[tr], make, 7 + s)
                    thr = fit_thresholds_cd(y[tr], sc, labels)
                    m = make().fit(x[tr], y[tr])
                    pred = m.predict(x[te])
                    qs.append(qwk(y[te], apply_thresholds(pred, thr, labels)))
                    fold_rows.append(dict(depth=depth, leaf=leaf, n=n, seed=s, fold=k, qwk=qs[-1]))
                    if k == 0:
                        steps.append(len(np.unique(np.round(m.predict(np.unique(x[tr]).reshape(-1, 1)), 6))))
                per_seed.append(np.mean(qs))
            rows.append(dict(depth=depth, leaf=leaf, n_trees=n, qwk=np.mean(per_seed), seed_sd=np.std(per_seed),
                             distinct_scores=int(np.mean(steps))))
            print(f"depth {depth} leaf {leaf:3d} N={n:3d}  QWK {np.mean(per_seed):.4f} (seed sd {np.std(per_seed):.4f})"
                  f"  distinct scores {int(np.mean(steps)):3d}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "alcohol_bagging.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "alcohol_bagging_folds.csv", index=False)




def make_submission(name="alcohol_tree_bagged", n=100, seed=0):
    """Bag n depth-3 / min-leaf-100 alcohol trees on all of train, cut points from 5-fold OOF scores of the same model."""
    from common import ID, SUBMISSIONS, write_submission
    path = SUBMISSIONS / f"{name}.csv"
    if path.exists():
        sys.exit(f"{path} exists; refusing to overwrite")
    train, test = load_data()
    x, y = train[["alcohol"]].to_numpy(), train[TARGET].to_numpy()
    labels = np.arange(3, 9)
    make = lambda: BagAlcohol(n, 3, 100, seed)
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
        s[va] = make().fit(x[tr], y[tr]).predict(x[va])
    thr = fit_thresholds_cd(y, s, labels)
    print("OOF QWK (optimistic):", round(qwk(y, apply_thresholds(s, thr, labels)), 4), "cuts:", np.round(thr, 3))
    pred = apply_thresholds(make().fit(x, y).predict(test[["alcohol"]].to_numpy()), thr, labels)
    write_submission(test[ID], pred, name)
    ref = pd.read_csv(SUBMISSIONS / "alcohol_tree.csv")[TARGET].to_numpy()
    print("class counts:", dict(zip(*np.unique(pred, return_counts=True))))
    print("agrees with S5 on", (pred == ref).mean().round(4), "of test wines;", (pred != ref).sum(), "differ")


if __name__ == "__main__":
    make_submission() if "--submit" in sys.argv else main()
