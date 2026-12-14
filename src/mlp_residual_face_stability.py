"""E31: is the chemistry correction g of E30 explainable feature by feature? FACE stability across 15 networks.

E30 model: y_hat = f(alcohol) + lambda * g(other ten features), lambda about 0.8. Here the 15 out-of-fold g networks
(base folds common.folds seed 42 x seeds 1-3, refitted exactly as in E30) are each explained with FACE on 1,000 of
their own held-out wines (the same wines for the three seeds of a fold). Per network and feature:
    mean |contribution|, share of the total, rank, and the direction = slope of the contribution on the
    standardised feature value (through 0), in quality points per SD of the feature.
Stability: mean pairwise Spearman correlation of the importance vectors, within a fold (seed to seed) and between folds;
how often each feature's direction agrees; the range of its rank.

Null check: in each fold one extra g is trained on the residuals randomly permuted across wines (no relation left
to the chemistry) and explained the same way. If the real networks' attributions are no larger than the null
networks', the per-feature story is noise.

Runs in the E27 environment (TF 2.10 / Python 3.10), from the repo root:
    uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \\
        --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_residual_face_stability.py
Writes results/mlp_residual_face_{per_network,stability,null}.csv and figures/mlp_face/residual_face_stability.png.
QUICK=1: one fold, one seed, 50 wines.
"""
import itertools
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_alcohol_constraints import ALC, OTHERS, design, fit_alive, predict  # noqa: E402
from mlp_face import FIGURES, RESULTS, SEEDS, FACEExplainer  # noqa: E402

import keras  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from common import FEATURES, TARGET, folds, load_data  # noqa: E402

QUICK = os.environ.get("QUICK") == "1"
NAMES = [FEATURES[i] for i in OTHERS]
N_WINES = 50 if QUICK else 1000
LAMBDA = 0.8  # E30, chosen on all out-of-fold rows


def explain(g, x):
    """FACE contributions (n, 10), intercepts and fidelity error for a plain ReLU network g."""
    face = FACEExplainer(keras.Model(g.inputs, g.outputs))
    c = np.array([face.explain(row)[0] for row in x])
    fidelity = np.abs(c.sum(1) - predict(g, x)).max()
    return c[:, 1:], c[:, 0], fidelity


def describe(c, x, tag):
    mean_abs = np.abs(c).mean(0)
    slope = (c * x).sum(0) / (x ** 2).sum(0)
    return pd.DataFrame(dict(**tag, feature=NAMES, mean_abs=mean_abs, share_pct=100 * mean_abs / mean_abs.sum(),
                             rank=pd.Series(-mean_abs).rank().astype(int).to_numpy(), slope_per_sd=slope))


def main():
    started = time.time()
    train_df, _ = load_data()
    X = design(train_df)
    y = train_df[TARGET].to_numpy().astype("float32")
    seeds = SEEDS[:1] if QUICK else SEEDS
    base_folds = list(folds(y))[:1] if QUICK else list(folds(y))
    rng = np.random.default_rng(0)

    per_net, null_rows, meta = [], [], []
    for fold, (tr, va) in enumerate(base_folds, start=1):
        scaler = StandardScaler().fit(X[tr])
        x_tr, x_va = (scaler.transform(d).astype("float32") for d in (X[tr], X[va]))
        wines = rng.choice(len(va), N_WINES, replace=False)
        xe = x_va[wines][:, OTHERS]
        for seed in seeds:  # same networks as E30: f, then g on f's residuals
            f, _, _ = fit_alive("stage1", seed, x_tr[:, ALC], y[tr])
            resid = (y[tr] - predict(f, x_tr[:, ALC])).astype("float32")
            g, _, _ = fit_alive("stage2", seed, x_tr[:, OTHERS], resid, check=False)
            c, intercept, fid = explain(g, xe)
            per_net.append(describe(c, xe, dict(fold=fold, seed=seed)))
            meta.append(dict(fold=fold, seed=seed, kind="real", fidelity=fid, intercept_min=intercept.min(),
                             intercept_max=intercept.max(), sd_output=predict(g, xe).std()))
        perm = rng.permutation(resid)  # null: residuals of the last seed, shuffled across wines
        g0, _, _ = fit_alive("stage2", 99, x_tr[:, OTHERS], perm, check=False)
        c0, intercept0, fid0 = explain(g0, xe)
        null_rows.append(describe(c0, xe, dict(fold=fold, seed="null")))
        meta.append(dict(fold=fold, seed="null", kind="null (permuted residuals)", fidelity=fid0,
                         intercept_min=intercept0.min(), intercept_max=intercept0.max(),
                         sd_output=predict(g0, xe).std()))
        print(f"fold {fold}/{len(base_folds)} done ({time.time() - started:.0f}s)", flush=True)

    per_net, null, meta = pd.concat(per_net), pd.concat(null_rows), pd.DataFrame(meta)
    if QUICK:
        print(per_net.round(4).to_string(index=False))
        print(meta.to_string(index=False))
        return

    # ------------------------------------------------------------ stability
    imp = per_net.pivot_table(index=["fold", "seed"], columns="feature", values="mean_abs")[NAMES]
    pairs = list(itertools.combinations(range(len(imp)), 2))
    rho = {(i, j): spearmanr(imp.iloc[i], imp.iloc[j]).statistic for i, j in pairs}
    same_fold = [r for (i, j), r in rho.items() if imp.index[i][0] == imp.index[j][0]]
    diff_fold = [r for (i, j), r in rho.items() if imp.index[i][0] != imp.index[j][0]]
    null_imp = null.pivot_table(index="fold", columns="feature", values="mean_abs")[NAMES]
    null_rho = [spearmanr(null_imp.iloc[i], null_imp.iloc[j]).statistic
                for i, j in itertools.combinations(range(len(null_imp)), 2)]

    g_ = per_net.groupby("feature")
    stab = pd.DataFrame({
        "mean_abs_real": g_["mean_abs"].mean(),
        "mean_abs_null": null.groupby("feature")["mean_abs"].mean(),
        "share_pct_mean": g_["share_pct"].mean(), "share_pct_sd": g_["share_pct"].std(),
        "rank_mean": g_["rank"].mean(), "rank_min": g_["rank"].min(), "rank_max": g_["rank"].max(),
        "slope_per_sd_mean": g_["slope_per_sd"].mean(), "slope_per_sd_sd": g_["slope_per_sd"].std(),
        "share_positive_slope": g_["slope_per_sd"].apply(lambda s: (s > 0).mean()),
    }).reindex(NAMES)
    stab["real_over_null"] = stab["mean_abs_real"] / stab["mean_abs_null"]
    stab["slope_in_final_score"] = LAMBDA * stab["slope_per_sd_mean"]
    stab["sign_agreement"] = np.maximum(stab["share_positive_slope"], 1 - stab["share_positive_slope"])
    stab["direction"] = np.where(stab["sign_agreement"] >= 14 / 15,
                                 np.where(stab["slope_per_sd_mean"] > 0, "raises quality", "lowers quality"),
                                 "inconsistent")
    stab = stab.sort_values("mean_abs_real", ascending=False)
    stab["spearman_with_quality"] = [spearmanr(train_df[f], y).statistic for f in stab.index]

    overall = pd.DataFrame([
        dict(measure="mean pairwise Spearman of importance, same fold (seed to seed)", value=np.mean(same_fold)),
        dict(measure="mean pairwise Spearman of importance, different folds", value=np.mean(diff_fold)),
        dict(measure="mean pairwise Spearman of importance, null networks", value=np.mean(null_rho)),
        dict(measure="total mean |contribution|, real g (mean of 15)",
             value=per_net.groupby(["fold", "seed"])["mean_abs"].sum().mean()),
        dict(measure="total mean |contribution|, null g (mean of 5)",
             value=null.groupby("fold")["mean_abs"].sum().mean()),
        dict(measure="SD of g output, real (mean of 15)", value=meta.loc[meta["kind"] == "real", "sd_output"].mean()),
        dict(measure="SD of g output, null (mean of 5)", value=meta.loc[meta["kind"] != "real", "sd_output"].mean()),
        dict(measure="FACE fidelity, max |sum - output| over all networks", value=meta["fidelity"].max()),
        dict(measure="features with a consistent direction (>= 14 of 15 networks)",
             value=int((stab["direction"] != "inconsistent").sum())),
    ])

    RESULTS.mkdir(exist_ok=True)
    per_net.to_csv(RESULTS / "mlp_residual_face_per_network.csv", index=False, float_format="%.6f")
    stab.reset_index().rename(columns={"index": "feature"}).to_csv(
        RESULTS / "mlp_residual_face_stability.csv", index=False, float_format="%.6f")
    pd.concat([null, meta]).to_csv(RESULTS / "mlp_residual_face_null.csv", index=False, float_format="%.6f")
    overall.to_csv(RESULTS / "mlp_residual_face_overall.csv", index=False, float_format="%.6f")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    order = list(stab.index[::-1])
    ypos = {f: i for i, f in enumerate(order)}
    jitter = np.random.default_rng(1).uniform(-0.15, 0.15, len(per_net))
    for ax, col, null_col, title in [
            (axes[0], "mean_abs", "mean_abs", "Size: mean |FACE contribution| of g"),
            (axes[1], "slope_per_sd", "slope_per_sd", "Direction: quality points per SD of the feature")]:
        ax.scatter(per_net[col], per_net["feature"].map(ypos) + jitter, s=14, color="#257de0", alpha=0.6,
                   label="real g (15 networks)")
        ax.scatter(null[null_col], null["feature"].map(ypos) - 0.3, s=14, marker="x", color="#9c9c9c",
                   label="null g, permuted residuals (5)")
        ax.set_yticks(range(len(order)), order)
        ax.set_title(title)
        if col == "slope_per_sd":
            ax.axvline(0, color="#666666", lw=0.8)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "residual_face_stability.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print("\nPer-feature stability over 15 networks (5 folds x 3 seeds):")
    print(stab.drop(columns=["share_positive_slope"]).round(4).to_string())
    print("\nOverall:")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
