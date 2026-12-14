"""E40: does total sulfur dioxide (or pH) have a step shape like alcohol, and can a straight line model it?

Alcohol is a staircase: mean quality is flat up to about 9.8 % and then rises in steps (E34-E38). The 5|6 boundary
analysis showed that the next largest mean gap between quality 5 and 6 belongs to total sulfur dioxide (TSD, -0.18 SD)
and then pH (+0.10 SD). This checks their shape and whether TSD helps once alcohol is known.

Parts:
    1. bins      10 quantile bins of alcohol, TSD and pH: mean quality and class shares
    2. one-feature fits on TSD: linear, log, hinge at 45 mg/L, linear + hinge, decreasing isotonic; linear on pH and
                 alcohol and the E38 alcohol isotonic as references
    3. within-alcohol: Spearman of TSD and pH with quality inside alcohol quintiles
    4. alcohol + TSD: E38 Iso(bin=0.2, cap=12.65) score and TSD in one linear regression, paired against the E38
                 isotonic alone
    5. weighted blend: w * (E38 alcohol isotonic) + (1 - w) * (TSD linear), with w in [0, 1] chosen by least squares
                 on 5-fold OOF predictions of the two models inside the training set (a mean ensemble would be w = 0.5)

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; in each outer training set the QWK cut
points are fitted on 4-fold inner OOF scores (inner seed = seed * 10 + fold), the model is refitted on the outer
training set and scores the held-out fold. R^2 is on the held-out fold.

Usage:  .venv/Scripts/python src/tsd_linear.py      (about 1 minute)
Writes results/tsd_linear_{bins,folds,summary,within_alcohol}.csv and figures/tsd_linear.png.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from common import ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
OUTER_SEEDS = (2026, 2027, 2028)
TSD = "total sulfur dioxide"
HINGE = 45.0
BLUE, GREY, TEXT, GRID = "#257de0", "#999999", "#191919", "#e7e7e7"


def features(kind, d):
    """Design matrix for a linear model on one feature."""
    t, p, a = d[TSD].to_numpy(float), d["pH"].to_numpy(float), d["alcohol"].to_numpy(float)
    return {
        "TSD linear": t[:, None],
        "TSD log": np.log(t)[:, None],
        "TSD hinge 45": np.maximum(t - HINGE, 0)[:, None],
        "TSD linear + hinge 45": np.c_[t, np.maximum(t - HINGE, 0)],
        "pH linear": p[:, None],
        "alcohol linear": a[:, None],
    }[kind]


class Model:
    """One scoring model; fit(d, y) on a DataFrame, score(d) returns a continuous quality score."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, d, y):
        if self.kind == "TSD isotonic":
            self.m = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(d[TSD].to_numpy(float), y)
        elif self.kind == "blend: w x alcohol isotonic + (1-w) x TSD linear":
            # weight learned on OOF predictions of the two base models, then both refitted on all of d
            p1, p2 = np.zeros(len(y)), np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(d, y):
                p1[b] = Model("alcohol isotonic").fit(d.iloc[a], y[a]).score(d.iloc[b])
                p2[b] = Model("TSD linear").fit(d.iloc[a], y[a]).score(d.iloc[b])
            self.w = float(np.clip(np.dot(y - p2, p1 - p2) / np.dot(p1 - p2, p1 - p2), 0, 1))
            self.base = [Model("alcohol isotonic").fit(d, y), Model("TSD linear").fit(d, y)]
        elif self.kind.startswith("alcohol isotonic"):
            self.iso = Iso(bin=0.2, cap=12.65).fit(d[["alcohol"]], y)
            if self.kind == "alcohol isotonic + TSD linear":
                self.lr = LinearRegression().fit(np.c_[self.iso.predict(d[["alcohol"]]), d[TSD]], y)
        else:
            self.m = LinearRegression().fit(features(self.kind, d), y)
        return self

    def score(self, d):
        if self.kind == "TSD isotonic":
            return self.m.predict(d[TSD].to_numpy(float))
        if self.kind.startswith("blend"):
            return self.w * self.base[0].score(d) + (1 - self.w) * self.base[1].score(d)
        if self.kind == "alcohol isotonic":
            return self.iso.predict(d[["alcohol"]])
        if self.kind == "alcohol isotonic + TSD linear":
            return self.lr.predict(np.c_[self.iso.predict(d[["alcohol"]]), d[TSD]])
        return self.m.predict(features(self.kind, d))


KINDS = ["TSD linear", "TSD log", "TSD hinge 45", "TSD linear + hinge 45", "TSD isotonic", "pH linear",
         "alcohol linear", "alcohol isotonic", "alcohol isotonic + TSD linear",
         "blend: w x alcohol isotonic + (1-w) x TSD linear"]


def run_fold(kind, d, y, tr, va, labels, seed):
    dtr, ytr = d.iloc[tr].reset_index(drop=True), y[tr]
    s = np.zeros(len(ytr))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(dtr, ytr):
        s[b] = Model(kind).fit(dtr.iloc[a], ytr[a]).score(dtr.iloc[b])
    pva = Model(kind).fit(dtr, ytr).score(d.iloc[va])
    pred = apply_thresholds(pva, fit_thresholds(ytr, s, labels), labels)
    return qwk(y[va], pred), r2_score(y[va], pva)


def bin_table(d, y):
    rows = []
    for f in ["alcohol", TSD, "pH"]:
        q = pd.qcut(d[f], 10, duplicates="drop")
        for k, (iv, g) in enumerate(pd.Series(y, index=d.index).groupby(q, observed=True), 1):
            x = d.loc[g.index, f]
            rows.append(dict(feature=f, bin=k, low=iv.left, high=iv.right, median=x.median(), n=len(g),
                             mean_quality=g.mean(), **{f"share_{c}": (g == c).mean() for c in range(3, 9)}))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    train, _ = load_data()
    d, y = train[["alcohol", TSD, "pH"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    # 1. bins
    bins = bin_table(d, y)
    bins.to_csv(RESULTS / "tsd_linear_bins.csv", index=False, float_format="%.4f")
    for f, g in bins.groupby("feature", sort=False):
        print(f"{f:22s} mean quality by decile: " + " ".join(f"{v:.2f}" for v in g.mean_quality))

    # 2 + 4. cross-validated fits
    rows = []
    for kind in KINDS:
        for seed in OUTER_SEEDS:
            for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(d, y), 1):
                q, r2 = run_fold(kind, d, y, tr, va, labels, seed * 10 + k)
                rows.append(dict(model=kind, seed=seed, fold=k, qwk=q, r2=r2))
        print(f"  {kind} done ({time.time() - t0:.0f}s)", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "tsd_linear_folds.csv", index=False, float_format="%.6f")
    summ = folds.groupby("model", sort=False).agg(qwk=("qwk", "mean"), qwk_sd=("qwk", "std"),
                                                  r2=("r2", "mean"), r2_sd=("r2", "std"))
    ref = folds[folds.model == "alcohol isotonic"].set_index(["seed", "fold"]).qwk
    diff = folds.set_index(["seed", "fold"]).groupby("model", sort=False).qwk.apply(lambda s: s - ref)
    summ["minus_alcohol_isotonic"] = diff.groupby(level=0).mean()
    summ["folds_better"] = diff.groupby(level=0).apply(lambda s: int((s > 0).sum()))
    # coefficients on all of train
    coef = {}
    for kind in ["TSD linear", "TSD hinge 45", "pH linear", "alcohol linear"]:
        m = Model(kind).fit(d, y).m
        coef[kind] = " ".join(f"{c:+.5f}" for c in m.coef_) + f" (intercept {m.intercept_:.3f})"
    m = Model("alcohol isotonic + TSD linear").fit(d, y).lr
    coef["alcohol isotonic + TSD linear"] = (f"{m.coef_[0]:+.4f} x iso score {m.coef_[1]:+.5f} x TSD "
                                             f"(intercept {m.intercept_:.3f})")
    coef["blend: w x alcohol isotonic + (1-w) x TSD linear"] = (
        f"w = {Model('blend: w x alcohol isotonic + (1-w) x TSD linear').fit(d, y).w:.4f}")
    summ["coefficients_all_train"] = pd.Series(coef)
    ws = []  # the learned weight in every outer training set
    for seed in OUTER_SEEDS:
        for tr, _ in StratifiedKFold(5, shuffle=True, random_state=seed).split(d, y):
            ws.append(Model("blend: w x alcohol isotonic + (1-w) x TSD linear").fit(d.iloc[tr], y[tr]).w)
    print(f"blend weight w over the 15 outer training sets: mean {np.mean(ws):.4f}, range {min(ws):.4f}-{max(ws):.4f}")
    summ = summ.reset_index()
    summ.to_csv(RESULTS / "tsd_linear_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 3. within alcohol quintiles
    strata = pd.qcut(d.alcohol, 5, duplicates="drop")
    within = []
    for iv, g in d.assign(q=y).groupby(strata, observed=True):
        within.append(dict(alcohol_low=iv.left, alcohol_high=iv.right, n=len(g),
                           spearman_tsd=spearmanr(g[TSD], g.q)[0], spearman_ph=spearmanr(g.pH, g.q)[0]))
    within = pd.DataFrame(within)
    within.to_csv(RESULTS / "tsd_linear_within_alcohol.csv", index=False, float_format="%.4f")
    print("\nSpearman with quality inside alcohol quintiles:")
    print(within.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"overall Spearman: alcohol {spearmanr(d.alcohol, y)[0]:.3f}, TSD {spearmanr(d[TSD], y)[0]:.3f}, "
          f"pH {spearmanr(d.pH, y)[0]:.3f}; alcohol-TSD {spearmanr(d.alcohol, d[TSD])[0]:.3f}")

    # figure: three shape panels on one quality axis, plus the paired gain of adding TSD to alcohol
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9]))
    r2 = summ.set_index("model").r2
    panels = [("alcohol", "alcohol (%)", "alcohol linear", "alcohol isotonic"),
              (TSD, "total sulfur dioxide (mg/L)", "TSD linear", "TSD isotonic"),
              ("pH", "pH", "pH linear", None)]
    for ax, (f, xlabel, lin, iso) in zip(axes[:3], panels):
        g = bins[bins.feature == f]
        m = Model(lin).fit(d, y)
        xs = np.linspace(g["median"].min(), g["median"].max(), 200)
        ax.plot(xs, m.score(pd.DataFrame({f: xs, **{c: 10.0 for c in d.columns if c != f}})),
                color=GREY, linewidth=1.5, linestyle="--", zorder=2)
        ax.plot(g["median"], g.mean_quality, color=BLUE, linewidth=1, alpha=0.5, zorder=2)
        ax.scatter(g["median"], g.mean_quality, s=36, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        note = f"out-of-fold R$^2$: linear {r2[lin]:.3f}"
        if iso:
            note += f", isotonic {r2[iso]:.3f}"
        ax.text(0.03, 0.96, note, transform=ax.transAxes, fontsize=8, color=TEXT, va="top")
        ax.set_xlabel(xlabel + ", decile median", fontsize=9)
        ax.set_ylim(5.25, 6.45)
        if f == TSD:
            ax.axvline(HINGE, color=GRID, linewidth=1, zorder=1)
            ax.text(HINGE * 1.04, 5.3, "45 mg/L", fontsize=7.5, color=GREY)
    axes[0].set_ylabel("mean quality in decile")
    axes[0].text(0.03, 0.88, "blue = decile means\ngrey dashes = linear fit", transform=axes[0].transAxes,
                 fontsize=8, color=TEXT, va="top")
    for ax in axes[1:3]:
        ax.set_yticklabels([])
    rng = np.random.default_rng(0)
    axes[3].axvline(0, color=TEXT, linewidth=0.8, linestyle=":")
    strips = [("alcohol isotonic + TSD linear", "regression on alcohol score + TSD"),
              ("blend: w x alcohol isotonic + (1-w) x TSD linear", f"blend with learned w (mean w = {np.mean(ws):.3f})")]
    for yy, (kind, lab) in enumerate(strips[::-1]):
        dd = diff.loc[kind].to_numpy()
        axes[3].scatter(dd, yy + rng.uniform(-0.18, 0.18, len(dd)), s=30, color=BLUE, edgecolor="white", linewidth=1)
        axes[3].vlines(dd.mean(), yy - 0.25, yy + 0.25, color=TEXT, linewidth=2)
        axes[3].text(-0.0068, yy + 0.3, f"{lab}\nmean {dd.mean():+.4f}, better on {int((dd > 0).sum())}/15 folds",
                     fontsize=7.5, color=TEXT, va="bottom")
    axes[3].set_yticks([])
    axes[3].set_ylim(-0.4, 1.65)
    axes[3].set_xlim(-0.007, 0.006)
    axes[3].set_xticks([-0.006, -0.003, 0, 0.003, 0.006])
    axes[3].set_xlabel("QWK change per outer fold", fontsize=9)
    axes[3].set_title("adding linear TSD to alcohol isotonic", fontsize=9, color=TEXT)
    for ax, title in zip(axes[:3], ["alcohol: a staircase", "total SO$_2$: flat, then a gentle slope",
                                    "pH: no shape"]):
        ax.set_title(title, fontsize=9, color=TEXT)
    for ax in axes:
        ax.grid(axis="y" if ax is not axes[3] else "x", color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.suptitle("Only alcohol has a staircase; total SO$_2$ is weak and nearly linear, pH is flat "
                 "(15,000 training wines, 10 equal-count bins)", x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "tsd_linear.png", dpi=150)
    plt.close(fig)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
