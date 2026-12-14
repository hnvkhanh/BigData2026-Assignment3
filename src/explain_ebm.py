"""Glass-box explanation of the EBM, compared with the post-hoc SHAP explanation of the LightGBM regression.

An EBM is additive: prediction = intercept + sum_t f_t(x). Each main-effect term f_j is a shape function of one
feature (a step function over its bins), and each pair term f_jk is a small 2-D table. The shape functions are the
model itself, not an approximation of it. EBM centres every term on the training data, so for the main effects
f_j(x_j) is on the same scale as a SHAP value (quality points, 0 = the average wine). That lets the EBM shape and
the LightGBM SHAP dependence be drawn on the same axes.

Usage:  python src/explain_ebm.py            # EBM on the 11 features (same settings as `ebm` in base_models.py)
        python src/explain_ebm.py --band     # EBM with `alcohol band` = floor(alcohol) added (`ebm_band`)

With --band, the alcohol effect in the comparisons is the sum of the `alcohol` and `alcohol band` terms.

Outputs (<dir> = figures/ebm or figures/ebm_band, <name> = ebm or ebm_band):
    <dir>/shapes.png               every main-effect shape function, +/- 1 sd over EBM's outer bags, shared y-axis
    <dir>/vs_shap.png              EBM shape vs LightGBM SHAP dependence for the 6 most important features
    <dir>/importance.png           mean |contribution| per feature: EBM vs LightGBM SHAP vs CatBoost SHAP
    results/<name>_terms.csv       importance of every term (main effects and pairs), test set
    results/<name>_vs_shap.csv     per feature: both importances, correlation and RMSE between EBM and SHAP values
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import make_ebm  # noqa: E402
from common import FEATURES, ROOT, TARGET, load_data, with_alcohol_band  # noqa: E402
from explain_shap import BLUE, GRID, TEXT, TEXT_2, fit_model, plt  # noqa: E402  (also sets the plot style)

ORANGE, AQUA, BLUE_LIGHT = "#f47230", "#00b894", "#84b9f3"  # categorical slots 2 and 3, blue step 250
SOURCE = {"alcohol band": "alcohol"}  # engineered term -> the raw feature it is derived from


def main_terms(ebm):
    """{term name: column index} for the one-feature terms."""
    return {n: t for t, n in enumerate(ebm.term_names_) if len(ebm.term_features_[t]) == 1}


def shape_on_grid(ebm, X_train, name, n=400):
    """Shape function of a main-effect term on a grid from the 0.5% to the 99.5% quantile, with +/- 1 sd."""
    t = ebm.term_names_.index(name)
    j = ebm.term_features_[t][0]
    lo, hi = np.quantile(X_train[name], [0.005, 0.995])
    if name in SOURCE:  # floor() band: band b covers [b, b + 1), so draw it there (EBM's own cuts sit at b + 0.5)
        grid = np.arange(lo, hi + 1)
    else:
        grid = np.unique(np.concatenate([np.linspace(lo, hi, n), X_train[name][(X_train[name] >= lo) & (X_train[name] <= hi)]]))
    idx = np.searchsorted(ebm.bins_[j][0], grid, side="right") + 1  # bin 0 is reserved for missing values
    score, sd = ebm.term_scores_[t][idx], ebm.standard_deviations_[t][idx]
    if name in SOURCE:  # close the last band at b + 1
        grid, score, sd = np.append(grid, hi + 1), np.append(score, score[-1]), np.append(sd, sd[-1])
    return grid, score, sd


def per_feature(contrib, names):
    """Sum term contributions (n, terms) into one column per raw feature, using SOURCE for engineered terms."""
    out = pd.DataFrame(0.0, index=range(len(contrib)), columns=FEATURES)
    for i, n in enumerate(names):
        out[SOURCE.get(n, n)] += contrib[:, i]
    return out


def style(ax):
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.grid(color=GRID, linewidth=0.6)


def plot_shapes(ebm, X_train, order, path, title):
    ncol = 4
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.9 * nrow), sharey=True)
    for ax, name in zip(axes.flat, order):
        grid, score, sd = shape_on_grid(ebm, X_train, name)
        ax.fill_between(grid, score - sd, score + sd, step="post", color=BLUE, alpha=0.15, linewidth=0)
        ax.step(grid, score, where="post", color=BLUE, linewidth=2)
        style(ax)
        ax.set_title(name + (" = floor(alcohol)" if name in SOURCE else ""), loc="left", fontsize=10)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("contribution (quality points)")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def binned_mean(x, s, n_bins=20):
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    keep = [b for b in range(len(edges) - 1) if (idx == b).any()]
    return [x[idx == b].mean() for b in keep], [s[idx == b].mean() for b in keep]


def plot_vs_shap(ebm_f, shap_f, X_test, features, path, title):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, f in zip(axes.flat, features):
        x = X_test[f].to_numpy()
        order = np.argsort(x, kind="stable")
        ax.scatter(x, shap_f[f], s=4, color=BLUE_LIGHT, alpha=0.35, linewidths=0, label="LightGBM SHAP, one dot per wine")
        ax.plot(*binned_mean(x, shap_f[f].to_numpy()), color=BLUE, linewidth=2, label="LightGBM SHAP, binned mean")
        ax.step(x[order], ebm_f[f].to_numpy()[order], where="post", color=ORANGE, linewidth=2,
                label="EBM shape function")
        style(ax)
        lo, hi = np.quantile(x, [0.005, 0.995])
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.set_xlabel(f)
    for ax in axes[:, 0]:
        ax.set_ylabel("contribution (quality points)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles[0].set_sizes([30])
    handles[0].set_alpha(1)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", color=TEXT, fontsize=11)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path)
    plt.close(fig)


def plot_importance(table, pair_total, path, title):
    t = table.sort_values("ebm")
    y = np.arange(len(t))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    series = [("ebm", "EBM main effects (exact)", ORANGE), ("shap_lgbm", "LightGBM, TreeSHAP", BLUE),
              ("shap_cat", "CatBoost, TreeSHAP", AQUA)]
    for k, (col, label, color) in enumerate(series):
        ax.barh(y + (1 - k) * h, t[col], height=h * 0.85, color=color, label=label)
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean |contribution| on the test set (quality points)")
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT_2)
    ax.set_title(title, loc="left", pad=22)
    ax.text(0, 1.015, f"EBM's 10 pair terms are not shown; their mean |contribution| sums to {pair_total:.3f}",
            transform=ax.transAxes, color=TEXT_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", action="store_true", help="add alcohol band = floor(alcohol), as in `ebm_band`")
    args = ap.parse_args()
    name = "ebm_band" if args.band else "ebm"
    label = "EBM + alcohol band" if args.band else "EBM"
    prep = with_alcohol_band if args.band else (lambda X: X)

    train, test = load_data()
    X, y = prep(train[FEATURES]), train[TARGET].to_numpy()
    X_test = prep(test.set_index("id")[FEATURES])

    ebm = make_ebm().fit(X, y)
    contrib = ebm.eval_terms(X_test)
    err = np.abs(ebm.intercept_ + contrib.sum(1) - ebm.predict(X_test)).max()
    print(f"additivity check: max |intercept + sum(terms) - prediction| = {err:.2e}")

    terms = pd.DataFrame({"term": ebm.term_names_, "kind": ["pair" if len(f) == 2 else "main" for f in ebm.term_features_],
                          "mean_abs": np.abs(contrib).mean(0)}).sort_values("mean_abs", ascending=False)
    terms["share_pct"] = 100 * terms.mean_abs / terms.mean_abs.sum()
    (ROOT / "results").mkdir(exist_ok=True)
    terms.to_csv(ROOT / "results" / f"{name}_terms.csv", index=False, float_format="%.5f")
    print(terms.round(4).to_string(index=False))

    # main effects, folded onto the raw features, vs exact TreeSHAP of the LightGBM regression (same test wines)
    mains = main_terms(ebm)
    ebm_f = per_feature(contrib[:, list(mains.values())], list(mains))
    lgbm = fit_model("lgbm", train[FEATURES], y)
    shap_f = pd.DataFrame(shap.TreeExplainer(lgbm).shap_values(test[FEATURES]), columns=FEATURES)
    cat_imp = pd.read_csv(ROOT / "results" / "shap_importance_cat.csv", index_col=0)["mean_abs_shap"]
    cmp = pd.DataFrame({"ebm": ebm_f.abs().mean(), "shap_lgbm": shap_f.abs().mean(), "shap_cat": cat_imp.reindex(FEATURES),
                        "corr_ebm_vs_shap_lgbm": [np.corrcoef(ebm_f[f], shap_f[f])[0, 1] for f in FEATURES],
                        "rmse_ebm_vs_shap_lgbm": [np.sqrt(np.mean((ebm_f[f] - shap_f[f]) ** 2)) for f in FEATURES]})
    cmp = cmp.sort_values("ebm", ascending=False)
    cmp.to_csv(ROOT / "results" / f"{name}_vs_shap.csv", float_format="%.5f")
    print("\nper feature (test set):\n" + cmp.round(4).to_string())

    out = ROOT / "figures" / name
    out.mkdir(parents=True, exist_ok=True)
    order = list(terms.term[terms.kind == "main"])
    plot_shapes(ebm, X, order, out / "shapes.png",
                f"{label}: shape function of each feature (shaded = +/- 1 sd over {ebm.outer_bags} bags; "
                "0 = average wine; x from 0.5% to 99.5% quantile)")
    plot_vs_shap(ebm_f, shap_f, test[FEATURES], list(cmp.index[:6]), out / "vs_shap.png",
                 f"{label} shape functions (glass box) vs LightGBM SHAP (post hoc), test set"
                 + ("; EBM alcohol = alcohol + alcohol band terms" if args.band else ""))
    pair_total = terms.mean_abs[terms.kind == "pair"].sum()
    plot_importance(cmp, pair_total, out / "importance.png", f"Feature importance: {label} vs SHAP")
    print("wrote", out)


if __name__ == "__main__":
    main()
