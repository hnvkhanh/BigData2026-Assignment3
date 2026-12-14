"""Post-hoc SHAP explanations for a tree model trained on the full training set.

Usage:  python src/explain_shap.py --model cat      # CatBoost regression (CAT_PARAMS in base_models.py)
        python src/explain_shap.py --model lgbm     # LightGBM regression (LGBM_BASE in base_models.py)

The model predicts a continuous quality score, and TreeSHAP splits each prediction exactly into
base value + one contribution per feature, in quality points. The predicted class comes from the QWK cut points
fitted on that model's OOF predictions (oof/<name>.npz).

Outputs:
    figures/shap_<model>/importance.png    mean |SHAP| per feature (global importance)
    figures/shap_<model>/beeswarm.png      per-wine SHAP values, coloured by feature value
    figures/shap_<model>/dependence.png    SHAP vs feature value for the top 4 features
    figures/shap_<model>/local.png         per-feature contributions for 3 example test wines
    results/shap_importance_<model>.csv    mean |SHAP| and mean signed SHAP per feature
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import CAT_PARAMS, LGBM_BASE, OOF_DIR  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data  # noqa: E402

# Colours (dataviz reference palette, light mode)
BLUE, BLUE_DARK, RED = "#257de0", "#0e3d7e", "#dc3c3d"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})


def fit_model(name, X, y):
    if name == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**CAT_PARAMS).fit(X, y)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X, y)


def plot_importance(imp, path, title):
    imp = imp.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(imp.index, imp.mean_abs_shap, color=BLUE, height=0.6)
    for i, v in enumerate(imp.mean_abs_shap):
        ax.text(v, i, f" {v:.3f}", va="center", color=TEXT_2, fontsize=8.5)
    ax.set_xlabel("mean |SHAP value|  (quality points)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_beeswarm(sv, X, path, title):
    shap.summary_plot(sv, X, cmap=SEQ, show=False, plot_size=(7.2, 4.8), alpha=0.6)
    fig = plt.gcf()
    fig.axes[0].set_title(title, loc="left", color=TEXT)
    fig.axes[0].set_xlabel("SHAP value  (effect on predicted quality, points)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_dependence(sv, X, features, path, title):
    fig, axes = plt.subplots(1, len(features), figsize=(3.0 * len(features), 3.2), sharey=True)
    for ax, f in zip(axes, features):
        j = list(X.columns).index(f)
        x, s = X[f].to_numpy(), sv[:, j]
        ax.scatter(x, s, s=4, color=BLUE, alpha=0.25, linewidths=0)
        # binned mean, to show the shape through the cloud
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        centers = [x[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        means = [s[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        ax.plot(centers, means, color=BLUE_DARK, linewidth=2)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.set_xlabel(f)
        lo, hi = np.quantile(x, [0.005, 0.995])
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    axes[0].set_ylabel("SHAP value (quality points)")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_local(sv, X, base, pred, cls, rows, path, title):
    fig, axes = plt.subplots(1, len(rows), figsize=(4.4 * len(rows), 4.0), sharex=True)
    for ax, r in zip(axes, rows):
        order = np.argsort(np.abs(sv[r]))  # largest contribution on top
        vals = sv[r][order]
        names = [f"{X.columns[j]} = {X.iloc[r, j]:g}" for j in order]
        ax.barh(names, vals, color=[BLUE if v > 0 else RED for v in vals], height=0.6)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"test id {X.index[r]}\nbase {base:.2f} -> score {pred[r]:.2f} -> class {cls[r]}",
                     loc="left", fontsize=9.5)
        ax.set_xlabel("contribution (quality points)")
    fig.suptitle(title + "   (blue raises the predicted quality, red lowers it)", x=0.01, ha="left",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cat", choices=["cat", "lgbm"])
    args = ap.parse_args()
    label = {"cat": "CatBoost regression", "lgbm": "LightGBM regression"}[args.model]
    oof_name = {"cat": "cat_reg", "lgbm": "lgbm_reg"}[args.model]

    train, test = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    X_test = test.set_index("id")[FEATURES]
    labels = np.sort(np.unique(y))

    model = fit_model(args.model, X, y)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)
    base = float(np.ravel(explainer.expected_value)[0])
    pred = model.predict(X_test)
    print(f"additivity check: max |base + sum(SHAP) - prediction| = {np.abs(base + sv.sum(1) - pred).max():.2e}")
    if args.model == "cat":  # cross-check against CatBoost's own SHAP implementation
        from catboost import Pool
        native = model.get_feature_importance(Pool(X_test), type="ShapValues")
        print(f"CatBoost native vs shap.TreeExplainer: max diff = {np.abs(native[:, :-1] - sv).max():.2e}")

    oof = np.load(OOF_DIR / f"{oof_name}.npz")["oof_score"]
    thr = fit_thresholds(y, oof, labels)
    cls = apply_thresholds(pred, thr, labels)

    out = ROOT / "figures" / f"shap_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    imp = pd.DataFrame({"mean_abs_shap": np.abs(sv).mean(0), "mean_shap": sv.mean(0),
                        "share_pct": 100 * np.abs(sv).mean(0) / np.abs(sv).mean(0).sum()}, index=FEATURES)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    (ROOT / "results").mkdir(exist_ok=True)
    imp.to_csv(ROOT / "results" / f"shap_importance_{args.model}.csv", float_format="%.5f")
    print(imp.round(4).to_string())

    plot_importance(imp, out / "importance.png", f"{label}: global feature importance (test set)")
    plot_beeswarm(sv, X_test, out / "beeswarm.png", f"{label}: SHAP values per wine (test set)")
    plot_dependence(sv, X_test, list(imp.index[:4]), out / "dependence.png",
                    f"{label}: how the top 4 features move the prediction (line = binned mean)")
    # one wine predicted low, one at the median score and one predicted high
    rows = [int(np.argmin(pred)), int(np.argsort(pred)[len(pred) // 2]), int(np.argmax(pred))]
    plot_local(sv, X_test, base, pred, cls, rows, out / "local.png", f"{label}: local explanations")
    print("wrote", out)


if __name__ == "__main__":
    main()
