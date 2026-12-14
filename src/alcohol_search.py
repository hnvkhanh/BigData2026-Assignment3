"""E38: configuration search for the alcohol-only decision tree and isotonic regression.

Every configuration is scored with the E34-E36 protocol, repeated over 3 outer seeds (2026, 2027, 2028) x 5 folds =
15 outer folds: in each outer training set the QWK cut points are fitted on 4-fold inner OOF scores, the model is
refitted on the whole outer training set and scored on the held-out fold.

Two numbers per search:
    per-config score       mean outer QWK of each fixed configuration. The best of ~100 is optimistic (it was picked
                           on the same folds it is scored on), so use it for the pattern, not as the final estimate.
    nested selection       in each outer fold the configuration with the best *inner* OOF QWK is chosen and only it is
                           scored on the held-out fold: the honest score of "tune, then predict".

Decision tree grid (DecisionTreeRegressor on alcohol, squared error):
    A  max_depth 1-6, 8, None  x  min_samples_leaf 1, 10, 25, 50, 100, 200, 400, 800
    B  max_leaf_nodes 3-8, 10, 12, 16, 24  x  min_samples_leaf 25, 100, 400            (best-first growth)
    C  cost-complexity pruning ccp_alpha 1e-4 ... 2e-3  x  min_samples_leaf 1, 50       (full tree, then pruned)

Isotonic grid (IsotonicRegression, increasing, out_of_bounds="clip"):
    bin    alcohol floored to a grid first: none (raw), 0.1, 0.2, 0.25, 0.5, 1.0 (= whole-number bands)
    cap    none, or above alcohol c in {12.5, 12.65, 13.0} predict the training mean of the wines above c instead
           (isotonic regression cannot go down; the cap lets it model the dip above about 12.7 %, E15/E34)
    increasing="auto" is not searched: it picks increasing here (Spearman +0.39), so it equals increasing=True.

Usage:  .venv/Scripts/python src/alcohol_search.py [--overwrite]
Writes results/alcohol_search_{configs,folds,selection}.csv, figures/alcohol_search.png and
submissions/alcohol_{tree,isotonic}_best.csv (the configuration chosen on all of train by 5-fold inner OOF QWK).
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, load_data, qwk, write_submission  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
OUTER_SEEDS = (2026, 2027, 2028)
BLUE, BLUE_DARK, RED, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#dc3c3d", "#191919", "#666666", "#e7e7e7"


class Iso(BaseEstimator, RegressorMixin):
    """Isotonic regression on (optionally floored) alcohol, with an optional flat cap above `cap`."""

    def __init__(self, bin=None, cap=None):
        self.bin, self.cap = bin, cap

    def _x(self, X):
        a = np.ravel(X["alcohol"]).astype(float)
        return a if self.bin is None else np.floor(a / self.bin + 1e-9) * self.bin

    def fit(self, X, y):
        a, x = np.ravel(X["alcohol"]).astype(float), self._x(X)
        low = np.ones(len(a), bool) if self.cap is None else a <= self.cap
        self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(x[low], np.asarray(y)[low])
        self.top_ = None if self.cap is None or (~low).sum() == 0 else float(np.asarray(y)[~low].mean())
        return self

    def predict(self, X):
        a, p = np.ravel(X["alcohol"]).astype(float), self.iso_.predict(self._x(X))
        if self.top_ is not None:
            p[a > self.cap] = self.top_
        return p


def tree_configs():
    out = []
    for d in [1, 2, 3, 4, 5, 6, 8, None]:
        for leaf in [1, 10, 25, 50, 100, 200, 400, 800]:
            out.append(("tree", f"depth={d}, leaf={leaf}", dict(max_depth=d, min_samples_leaf=leaf)))
    for n in [3, 4, 5, 6, 7, 8, 10, 12, 16, 24]:
        for leaf in [25, 100, 400]:
            out.append(("tree", f"max_leaves={n}, leaf={leaf}", dict(max_leaf_nodes=n, min_samples_leaf=leaf)))
    for a in [1e-4, 2e-4, 5e-4, 1e-3, 2e-3]:
        for leaf in [1, 50]:
            out.append(("tree", f"ccp_alpha={a:g}, leaf={leaf}", dict(ccp_alpha=a, min_samples_leaf=leaf)))
    return out


def iso_configs():
    return [("isotonic", f"bin={b}, cap={c}", dict(bin=b, cap=c))
            for b in [None, 0.1, 0.2, 0.25, 0.5, 1.0] for c in [None, 12.5, 12.65, 13.0]]


def make(family, params):
    if family == "tree":
        return DecisionTreeRegressor(**params, random_state=42)
    return Iso(**params)


def evaluate(family, params, X, y, tr, va, labels, seed):
    """(inner OOF QWK, outer QWK, outer predictions) for one configuration on one outer fold."""
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
        s[b] = make(family, params).fit(Xtr.iloc[a], ytr[a]).predict(Xtr.iloc[b])
    thr = fit_thresholds(ytr, s, labels)
    inner = qwk(ytr, apply_thresholds(s, thr, labels))
    pred = apply_thresholds(make(family, params).fit(Xtr, ytr).predict(X.iloc[va]), thr, labels)
    return inner, qwk(y[va], pred)


def choose_on_all(configs, X, y, labels):
    """Configuration with the best 5-fold OOF QWK on all of train, its cut points and its fitted model."""
    best = None
    for family, name, params in configs:
        s = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
            s[b] = make(family, params).fit(X.iloc[a], y[a]).predict(X.iloc[b])
        thr = fit_thresholds(y, s, labels)
        q = qwk(y, apply_thresholds(s, thr, labels))
        if best is None or q > best[0]:
            best = (q, family, name, params, thr)
    q, family, name, params, thr = best
    return name, q, thr, make(family, params).fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/alcohol_*_best.csv")
    args = ap.parse_args()
    t0 = time.time()
    train, test = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    configs = tree_configs() + iso_configs()
    splits = [(seed, k, tr, va) for seed in OUTER_SEEDS
              for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1)]
    print(f"{len(configs)} configurations x {len(splits)} outer folds", flush=True)

    rows = []
    for i, (family, name, params) in enumerate(configs, 1):
        for seed, k, tr, va in splits:
            inner, outer = evaluate(family, params, X, y, tr, va, labels, seed * 10 + k)
            rows.append(dict(family=family, config=name, seed=seed, fold=k, inner_qwk=inner, outer_qwk=outer))
        if i % 20 == 0:
            print(f"  {i}/{len(configs)} done ({time.time() - t0:.0f}s)", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "alcohol_search_folds.csv", index=False, float_format="%.6f")

    # per-config scores, paired with the E34 tree (depth 3, leaf 100) and the E36 isotonic default
    key = ["seed", "fold"]
    ref_tree = folds[folds.config == "depth=3, leaf=100"].set_index(key).outer_qwk
    ref_iso = folds[folds.config == "bin=None, cap=None"].set_index(key).outer_qwk
    cfg = []
    for (family, name), g in folds.groupby(["family", "config"], sort=False):
        o = g.set_index(key).outer_qwk
        cfg.append(dict(family=family, config=name, qwk_mean=o.mean(), qwk_sd=o.std(ddof=0),
                        inner_qwk_mean=g.inner_qwk.mean(),
                        minus_e34_tree=(o - ref_tree).mean(), folds_better_than_e34_tree=int((o > ref_tree).sum()),
                        minus_e36_isotonic=(o - ref_iso).mean(),
                        folds_better_than_e36_isotonic=int((o > ref_iso).sum())))
    cfg = pd.DataFrame(cfg).sort_values("qwk_mean", ascending=False).reset_index(drop=True)
    cfg.to_csv(RESULTS / "alcohol_search_configs.csv", index=False, float_format="%.6f")
    show = ["config", "qwk_mean", "qwk_sd", "minus_e34_tree", "folds_better_than_e34_tree"]
    for fam in ["tree", "isotonic"]:
        print(f"\n{fam}: top 10 of {int((cfg.family == fam).sum())} configurations (15 outer folds; optimistic):")
        print(cfg[cfg.family == fam].head(10)[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nisotonic, all configurations:")
    print(cfg[cfg.family == "isotonic"][show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # nested selection: choose on inner OOF QWK, score on the held-out fold
    sel = []
    for label, fams in [("tree", ["tree"]), ("isotonic", ["isotonic"]), ("tree or isotonic", ["tree", "isotonic"])]:
        g = folds[folds.family.isin(fams)]
        picks = g.loc[g.groupby(key).inner_qwk.idxmax()].set_index(key)
        d = picks.outer_qwk - ref_tree.loc[picks.index]
        sel.append(dict(search=label, qwk_mean=picks.outer_qwk.mean(), qwk_sd=picks.outer_qwk.std(ddof=0),
                        minus_e34_tree=d.mean(), minus_e34_tree_sd=d.std(ddof=0),
                        folds_better_than_e34_tree=int((d > 0).sum()), folds_worse=int((d < 0).sum()),
                        configs_chosen="; ".join(f"{c} ({n})" for c, n in picks.config.value_counts().items())))
    for name, ref in [("fixed: E34 tree (depth=3, leaf=100)", ref_tree), ("fixed: E36 isotonic", ref_iso)]:
        sel.append(dict(search=name, qwk_mean=ref.mean(), qwk_sd=ref.std(ddof=0),
                        minus_e34_tree=(ref - ref_tree).mean()))
    sel = pd.DataFrame(sel)
    sel.to_csv(RESULTS / "alcohol_search_selection.csv", index=False, float_format="%.6f")
    print("\nnested selection (honest):")
    print(sel.drop(columns="configs_chosen").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for _, r in sel.dropna(subset=["configs_chosen"]).iterrows():
        print(f"  {r.search}: chosen {r.configs_chosen}")

    # final configurations chosen on all of train; submissions
    for fam, configs_f in [("tree", tree_configs()), ("isotonic", iso_configs())]:
        name, q, thr, model = choose_on_all(configs_f, X, y, labels)
        grid = pd.DataFrame({"alcohol": np.round(np.arange(8.0, 14.01, 0.01), 2)})
        cls = apply_thresholds(model.predict(grid), thr, labels)
        ch = np.r_[True, cls[1:] != cls[:-1]]
        rule = ", ".join(f">= {a:.2f}: {c}" for a, c in zip(grid.alcohol[ch], cls[ch]))
        pred = apply_thresholds(model.predict(test[["alcohol"]]), thr, labels)
        print(f"\nfinal {fam}: {name} (5-fold OOF QWK {q:.4f}, optimistic); class by alcohol: {rule}")
        out = f"alcohol_{fam}_best"
        if (SUBMISSIONS / f"{out}.csv").exists() and not args.overwrite:
            print(f"  submissions/{out}.csv exists, not overwriting (use --overwrite)")
        else:
            write_submission(test[ID], pred, out)
            print(f"  wrote submissions/{out}.csv; test class counts "
                  f"{pd.Series(pred).value_counts().sort_index().to_dict()}")

    # figure: per-config score against model size for the trees, and the isotonic grid
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    t = cfg[cfg.family == "tree"].copy()
    leaves = {n: make("tree", p).fit(X, y).get_n_leaves() for _, n, p in tree_configs()}
    t["leaves"] = t.config.map(leaves)
    ax1.scatter(t.leaves, t.qwk_mean, s=22, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.8)
    e34 = t[t.config == "depth=3, leaf=100"]
    ax1.scatter(e34.leaves, e34.qwk_mean, s=60, color=RED, edgecolor="white", linewidth=1, zorder=3,
                label="E34 tree (depth 3, leaf 100)")
    ax1.set_xscale("log")
    ticks = [2, 3, 4, 6, 8, 12, 16, 24, 32, 64]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([str(v) for v in ticks])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("leaves of the tree fitted on all of train (log scale)")
    ax1.set_ylabel("mean QWK over 15 outer folds")
    hidden = int((t.qwk_mean < 0.40).sum())
    ax1.set_title("Decision tree: every configuration" + (f" ({hidden} below 0.40 not shown)" if hidden else ""),
                  loc="left", fontsize=10.5, color=TEXT)
    ax1.set_ylim(max(0.40, t.qwk_mean.min() - 0.002), t.qwk_mean.max() + 0.003)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    iso = cfg[cfg.family == "isotonic"].copy()
    iso["bin"] = iso.config.str.extract(r"bin=([^,]+)")[0]
    iso["cap"] = iso.config.str.extract(r"cap=(.+)$")[0]
    bins = ["None", "0.1", "0.2", "0.25", "0.5", "1.0"]
    caps = ["None", "12.5", "12.65", "13.0"]
    colours = {"None": "#999999", "12.5": "#84b9f3", "12.65": BLUE, "13.0": BLUE_DARK}
    for j, c in enumerate(caps):
        v = iso.set_index(["bin", "cap"]).qwk_mean.reindex([(b, c) for b in bins]).to_numpy()
        ax2.bar(np.arange(len(bins)) + (j - 1.5) * 0.2, v, width=0.18, color=colours[c],
                label=f"cap {c}" if c != "None" else "no cap")
    ax2.set_xticks(range(len(bins)))
    ax2.set_xticklabels(["raw" if b == "None" else b for b in bins])
    ax2.set_xlabel("alcohol floored to a grid of (%)")
    ax2.set_ylim(ax1.get_ylim()[0], ax1.get_ylim()[1] + 0.003)
    ax2.set_title("Isotonic regression: bin x cap", loc="left", fontsize=10.5, color=TEXT)
    ax2.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", columnspacing=0.8, handlelength=1.2)
    for ax in (ax1, ax2):
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Alcohol-only configuration search (per-config scores are optimistic; see the nested selection)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_search.png", dpi=150)
    plt.close(fig)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
