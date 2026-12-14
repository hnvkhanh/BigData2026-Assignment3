"""Alcohol vs quality on the training data, in three panels sharing the alcohol axis (0.1 % bins).

    1. wines per bin
    2. mean quality per bin with a 95 % confidence interval, and the mean of each whole-number alcohol band
    3. the quality-class mix per bin (100 % stacked; diverging colours: reds = 3-5, blues = 6-8)

Bins: alcohol rounded to 0.1 %; the few wines below 9.0 % join the 9.0 bin and those at 13.0 % or above form one
"13+" bin, so every bin has at least 15 wines. Colour ramps validated with the dataviz validator (--ordinal, light).

Usage:  .venv/Scripts/python src/plot_alcohol_quality.py
Writes figures/alcohol_quality.png and results/alcohol_quality_bins.csv (the numbers behind every panel).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, load_data  # noqa: E402

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, BLUE_DARK = "#257de0", "#0e3d7e"
# quality 3..8: red arm dark -> light (3, 4, 5), blue arm light -> dark (6, 7, 8)
CLASS_COLOURS = {3: "#a8262a", 4: "#e0534d", 5: "#f29d92", 6: "#84b9f3", 7: "#257de0", 8: "#0e3d7e"}
LABEL_INK = {3: "#ffffff", 4: "#ffffff", 5: TEXT, 6: TEXT, 7: "#ffffff", 8: "#ffffff"}

plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True,
})


def bins(train):
    a = train["alcohol"].to_numpy()
    b = np.clip(np.round(a, 1), 9.0, 13.0)
    df = pd.DataFrame(dict(bin=b, q=train[TARGET].to_numpy()))
    g = df.groupby("bin").q
    out = pd.DataFrame(dict(wines=g.size(), mean_quality=g.mean(), sd=g.std(ddof=1)))
    out["ci95"] = 1.96 * out.sd / np.sqrt(out.wines)
    mix = pd.crosstab(df["bin"], df["q"], normalize="index")
    for c in mix.columns:
        out[f"share_{c}"] = mix[c]
    out["label"] = [("13+" if v >= 13 else f"{v:.1f}") for v in out.index]
    return out.reset_index()


def main():
    train, _ = load_data()
    t = bins(train)
    t.to_csv(ROOT / "results" / "alcohol_quality_bins.csv", index=False, float_format="%.4f")
    a, q = train["alcohol"].to_numpy(), train[TARGET].to_numpy()
    x = t["bin"].to_numpy()
    w = 0.085  # bar width; the remaining 0.015 is the surface gap between neighbouring bins

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9.2), sharex=True,
                                        gridspec_kw=dict(height_ratios=[1, 1.6, 2.1], hspace=0.28))

    # 1. wines per bin
    ax1.bar(x, t.wines, width=w, color=BLUE)
    for xi, n in zip(x, t.wines):
        if n >= 1000:
            ax1.text(xi, n, f"{n:,}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    ax1.set_ylabel("wines")
    ax1.set_title("1. Most wines have 9-10% alcohol (15,000 training wines, 0.1% bins)", loc="left", fontsize=10.5)
    ax1.grid(axis="y", color=GRID, linewidth=0.6)

    # 2. mean quality per bin + band means
    for lo, hi in [(9.0, 9.95), (10.0, 10.95), (11.0, 11.95), (12.0, 12.95)]:
        k = int(lo)
        m = q[np.floor(a) == k].mean() if k > 9 else q[a < 10].mean()  # whole-number band: floor(alcohol)
        ax2.hlines(m, lo - 0.05, hi + 0.05, color=BLUE_DARK, linewidth=2, alpha=0.35)
        ax2.text(lo + 0.42, m - 0.2, f"band mean {m:.2f}", fontsize=8, color=TEXT, va="top", ha="center")
    ax2.errorbar(x, t.mean_quality, yerr=t.ci95, fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=0)
    ax2.scatter(x, t.mean_quality, s=28, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for v in (10, 11, 12):
        for ax in (ax1, ax2, ax3):
            ax.axvline(v - 0.05, color=TEXT_2, linewidth=0.8, linestyle="--", zorder=0)
    ax2.set_ylabel("mean quality")
    ax2.set_ylim(5.05, 6.95)
    ax2.grid(axis="y", color=GRID, linewidth=0.6)
    ax2.set_title("2. Mean quality jumps at 10, 11 and 12% and is flat in between (bars = 95% CI; "
                  "dashed = whole-number boundaries)", loc="left", fontsize=10.5)

    # 3. class mix, 100 % stacked
    bottom = np.zeros(len(t))
    for c in sorted(CLASS_COLOURS):
        share = t[f"share_{c}"].fillna(0).to_numpy()
        ax3.bar(x, share, width=w, bottom=bottom, color=CLASS_COLOURS[c], edgecolor=SURFACE, linewidth=0.6)
        for xi, b0, s in zip(x, bottom, share):
            if s >= 0.12:
                ax3.text(xi, b0 + s / 2, f"{100 * s:.0f}", ha="center", va="center", fontsize=6.5,
                         color=LABEL_INK[c])
        bottom += share
    ax3.set_ylim(0, 1)
    ax3.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax3.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax3.set_ylabel("share of wines")
    ax3.set_title("3. Class mix per bin (numbers = % of the bin, shown when >= 12%): class 5 gives way to 6 at 10%, "
                  "7 grows at 11%, 8 peaks at 12-12.6%", loc="left", fontsize=10.5)
    ax3.legend(handles=[Patch(color=CLASS_COLOURS[c], label=f"quality {c}") for c in sorted(CLASS_COLOURS)],
               ncol=6, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax3.set_xticks(np.arange(9.0, 13.01, 0.5))
    ax3.set_xticklabels([f"{v:.1f}" if v < 13 else "13+" for v in np.arange(9.0, 13.01, 0.5)])
    ax3.set_xlabel("alcohol (%), 0.1% bins (below 9.0 joined to 9.0; 13.0 and above pooled)")
    ax3.set_xlim(8.93, 13.07)

    fig.savefig(ROOT / "figures" / "alcohol_quality.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(t[["label", "wines", "mean_quality", "ci95"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
