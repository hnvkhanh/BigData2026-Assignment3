"""Figure: the quality labels in 2-D, by PCA and t-SNE on the 11 standardised features.

Row 1 is PCA, row 2 is t-SNE, row 3 is the same t-SNE map coloured by alcohol (perplexity 30, PCA init, all 15,000 training wines). The first column colours every wine
by quality on a light-to-dark ramp; the next six columns show one class each in blue over all wines in grey, with the
class mean as a black cross, so the rare classes 3, 4 and 8 are not hidden under classes 5 and 6.

Usage:  .venv/Scripts/python src/plot_embedding.py      (t-SNE takes about 1-2 minutes)
Writes figures/embedding_pca_tsne.png and results/embedding_pca_loadings.csv.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, load_data  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BLUE, GREY, TEXT, GRID = "#257de0", "#d4d4d4", "#191919", "#e7e7e7"
ALC = LinearSegmentedColormap.from_list("alcohol", ["#cfe3f9", "#257de0", "#0b2f5e"])  # light -> dark blue
ALC_BANDS = [(0, 9.5), (9.5, 10), (10, 10.5), (10.5, 11), (11, 12), (12, 99)]
RAMP = LinearSegmentedColormap.from_list("quality", ["#f2b134", "#c75b7a", "#2f2a7a"])  # light warm -> dark cool


def main():
    t0 = time.time()
    train, _ = load_data()
    feats = [c for c in train.columns if c not in ("id", TARGET)]
    X = StandardScaler().fit_transform(train[feats])
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    pca = PCA(n_components=len(feats), random_state=42).fit(X)
    Zp = pca.transform(X)[:, :2]
    ev = pca.explained_variance_ratio_
    load = pd.DataFrame(pca.components_[:3].T, index=feats, columns=["PC1", "PC2", "PC3"])
    load["corr_PC1_quality"] = np.nan
    load.loc[feats[0], "corr_PC1_quality"] = np.corrcoef(Zp[:, 0], y)[0, 1]
    load.to_csv(RESULTS / "embedding_pca_loadings.csv", float_format="%.4f")
    print("PCA explained variance:", " ".join(f"{v:.3f}" for v in ev[:5]))
    print(load[["PC1", "PC2"]].round(3).to_string())
    print(f"corr(quality, PC1) = {np.corrcoef(Zp[:, 0], y)[0, 1]:+.3f}, corr(quality, PC2) = "
          f"{np.corrcoef(Zp[:, 1], y)[0, 1]:+.3f}")

    Zt = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(X)
    print(f"t-SNE done ({time.time() - t0:.0f}s)")

    rows = [("PCA", Zp, f"PC1 ({ev[0]:.0%} of variance)", f"PC2 ({ev[1]:.0%})"),
            ("t-SNE", Zt, "t-SNE 1", "t-SNE 2")]
    fig, axes = plt.subplots(3, 7, figsize=(19, 9.0), layout="constrained")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(y))
    for r, (name, Z, xl, yl) in enumerate(rows):
        ax = axes[r, 0]
        sc = ax.scatter(Z[order, 0], Z[order, 1], c=y[order], cmap=RAMP, vmin=3, vmax=8, s=2, alpha=0.6,
                        linewidths=0, rasterized=True)
        ax.set_title(f"{name}: all wines by quality", fontsize=9, color=TEXT)
        ax.set_ylabel(yl, fontsize=8.5)
        if r == 0:
            cax = ax.inset_axes([0.06, 0.93, 0.5, 0.035])
            cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=labels)
            cb.solids.set_alpha(1)
            cb.ax.tick_params(labelsize=7, length=2)
            cb.outline.set_visible(False)
        for c, ax in zip(labels, axes[r, 1:]):
            m = y == c
            ax.scatter(Z[~m, 0], Z[~m, 1], s=1.5, color=GREY, linewidths=0, rasterized=True)
            ax.scatter(Z[m, 0], Z[m, 1], s=3 if m.sum() > 1000 else 6, color=BLUE,
                       alpha=0.35 if m.sum() > 1000 else 0.8, linewidths=0, rasterized=True)
            ax.scatter(*Z[m].mean(0), marker="x", s=60, color=TEXT, linewidths=2, zorder=4)
            ax.set_title(f"quality {c}  (n = {m.sum():,})", fontsize=9, color=TEXT)
        lo, hi = np.percentile(Z, 0.2, axis=0), np.percentile(Z, 99.8, axis=0)
        pad = 0.05 * (hi - lo)
        for ax in axes[r]:
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1] * (4 if ax is axes[r, 0] and r == 0 else 1))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(xl, fontsize=8)
            for sp in ax.spines.values():
                sp.set_color(GRID)
    # row 3: the same t-SNE map coloured by alcohol, then one alcohol band per panel
    alc = train["alcohol"].to_numpy(float)
    Z, r = Zt, 2
    lo, hi = np.percentile(Z, 0.2, axis=0), np.percentile(Z, 99.8, axis=0)
    pad = 0.05 * (hi - lo)
    ax = axes[r, 0]
    lo_a, hi_a = np.percentile(alc, [1, 99])
    sc = ax.scatter(Z[order, 0], Z[order, 1], c=alc[order], cmap=ALC, vmin=lo_a, vmax=hi_a, s=2, alpha=0.7,
                    linewidths=0, rasterized=True)
    ax.set_title("t-SNE: all wines by alcohol", fontsize=9, color=TEXT)
    ax.set_ylabel("t-SNE 2", fontsize=8.5)
    cax = ax.inset_axes([0.06, 0.93, 0.5, 0.035])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[9, 10, 11, 12, 13])
    cb.solids.set_alpha(1)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    for (a0, a1), ax in zip(ALC_BANDS, axes[r, 1:]):
        m = (alc >= a0) & (alc < a1)
        ax.scatter(Z[~m, 0], Z[~m, 1], s=1.5, color=GREY, linewidths=0, rasterized=True)
        ax.scatter(Z[m, 0], Z[m, 1], s=3 if m.sum() > 1000 else 5, color=BLUE,
                   alpha=0.35 if m.sum() > 1000 else 0.7, linewidths=0, rasterized=True)
        ax.scatter(*Z[m].mean(0), marker="x", s=60, color=TEXT, linewidths=2, zorder=4)
        lab = f"alcohol < {a1:g} %" if a0 == 0 else (f"alcohol >= {a0:g} %" if a1 > 50 else f"alcohol {a0:g}-{a1:g} %")
        ax.set_title(f"{lab}  (n = {m.sum():,})\nmean quality {y[m].mean():.2f}", fontsize=9, color=TEXT)
    for ax in axes[r]:
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    hi7 = y >= 7
    print(f"t-SNE: corr(alcohol, axis 1) = {np.corrcoef(alc, Z[:, 0])[0, 1]:+.3f}, "
          f"corr(alcohol, axis 2) = {np.corrcoef(alc, Z[:, 1])[0, 1]:+.3f}; mean alcohol of 7-8s {alc[hi7].mean():.2f} "
          f"vs others {alc[~hi7].mean():.2f}")
    # alcohol of each wine's 15 nearest t-SNE neighbours vs its own: how much the map keeps alcohol together
    from sklearn.neighbors import NearestNeighbors
    nb = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    print(f"corr(alcohol, mean alcohol of 15 t-SNE neighbours) = {np.corrcoef(alc, alc[nb].mean(1))[0, 1]:.3f}; "
          f"same for quality = {np.corrcoef(y, y[nb].mean(1))[0, 1]:.3f}")

    fig.suptitle("Quality labels on PCA and t-SNE of the 11 standardised features: every class sits inside the same "
                 "cloud. Bottom row: the same t-SNE map by alcohol (blue = the group, grey = all other wines, x = group mean)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.savefig(FIGURES / "embedding_pca_tsne.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
