"""E26: replace the boosted regressor with one interpretable regression tree.

Tree depth and leaf size are selected using inner out-of-fold QWK thresholds.
An outer CV compares the selected single tree with the LightGBM regressor.

Writes results/single_tree_regressor_*.csv (incl. _leaves.csv: one rule per leaf), figures/single_tree_regressor.png and
submissions/single_tree.csv (the full-data tree with its fitted cut points, applied to test.csv).
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.tree import DecisionTreeRegressor, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import (  # noqa: E402
    FEATURES, ID, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk, write_submission,
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUTER_SPLITS = 5
INNER_SPLITS = 4
SEED = 42
OUTER_SEED = 2026
TREE_GRID = list(ParameterGrid({"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [50, 100, 200]}))


def inner_oof_scores(X, y, model_factory, seed):
    scores = np.zeros(len(y), dtype=float)
    splitter = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(X, y):
        model = model_factory()
        model.fit(X.iloc[train_idx], y[train_idx])
        scores[valid_idx] = model.predict(X.iloc[valid_idx])
    return scores


def select_tree(X, y, labels, seed):
    candidates = []
    for params in TREE_GRID:
        scores = inner_oof_scores(
            X,
            y,
            lambda params=params: DecisionTreeRegressor(**params, random_state=SEED),
            seed,
        )
        thresholds = fit_thresholds(y, scores, labels)
        candidate_qwk = qwk(y, apply_thresholds(scores, thresholds, labels))
        candidates.append((candidate_qwk, params, scores, thresholds))
    return max(
        candidates,
        key=lambda item: (item[0], -item[1]["max_depth"], item[1]["min_samples_leaf"]),
    )


def leaf_rules(model, thresholds, labels):
    """One row per leaf, left to right: the path of conditions, its wines, mean quality and predicted class."""
    tree_ = model.tree_
    rows = []

    def describe(bounds):
        parts = []
        for name, (low, high) in bounds.items():  # one range per feature, in the order the tree first used it
            if low is not None and high is not None:
                parts.append(f"{low:.2f} < {name} <= {high:.2f}")
            elif high is not None:
                parts.append(f"{name} <= {high:.2f}")
            else:
                parts.append(f"{name} > {low:.2f}")
        return " and ".join(parts)

    def walk(node, bounds):
        left, right = tree_.children_left[node], tree_.children_right[node]
        if left == -1:
            mean = float(tree_.value[node].ravel()[0])
            rows.append({
                "leaf": len(rows) + 1,
                "rule": describe(bounds),
                "wines": int(tree_.n_node_samples[node]),
                "mean_quality": mean,
                "predicted_class": int(apply_thresholds(np.array([mean]), thresholds, labels)[0]),
            })
            return
        name, cut = FEATURES[tree_.feature[node]], tree_.threshold[node]
        low, high = bounds.get(name, (None, None))
        walk(left, {**bounds, name: (low, cut)})
        walk(right, {**bounds, name: (cut, high)})

    walk(0, {})
    return pd.DataFrame(rows)


def confusion_tables(y, pred, labels):
    counts = confusion_matrix(y, pred, labels=labels)
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0) * 100
    counts_df = pd.DataFrame(counts, index=labels, columns=labels)
    percentages_df = pd.DataFrame(percentages, index=labels, columns=labels)
    counts_df.index.name = percentages_df.index.name = "actual_quality"
    counts_df.columns.name = percentages_df.columns.name = "predicted_quality"
    return counts_df, percentages_df


def main():
    started = time.time()
    train, test = load_data()
    X = train[FEATURES]
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outer = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=OUTER_SEED)
    tree_predictions = np.zeros(len(y), dtype=int)
    lgbm_predictions = np.zeros(len(y), dtype=int)
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(outer.split(X, y), start=1):
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y[train_idx]
        X_valid = X.iloc[valid_idx]
        y_valid = y[valid_idx]
        inner_seed = OUTER_SEED + fold

        tree_qwk, tree_params, tree_oof, tree_thresholds = select_tree(X_train, y_train, labels, inner_seed)
        tree_model = DecisionTreeRegressor(**tree_params, random_state=SEED).fit(X_train, y_train)
        tree_pred = apply_thresholds(tree_model.predict(X_valid), tree_thresholds, labels)
        tree_predictions[valid_idx] = tree_pred

        lgbm_oof = inner_oof_scores(
            X_train,
            y_train,
            lambda: LGBMRegressor(n_estimators=800, **LGBM_BASE),
            inner_seed,
        )
        lgbm_thresholds = fit_thresholds(y_train, lgbm_oof, labels)
        lgbm_model = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X_train, y_train)
        lgbm_pred = apply_thresholds(lgbm_model.predict(X_valid), lgbm_thresholds, labels)
        lgbm_predictions[valid_idx] = lgbm_pred

        tree_fold_qwk = qwk(y_valid, tree_pred)
        lgbm_fold_qwk = qwk(y_valid, lgbm_pred)
        fold_rows.append(
            {
                "fold": fold,
                "tree_max_depth": tree_params["max_depth"],
                "tree_min_samples_leaf": tree_params["min_samples_leaf"],
                "tree_actual_depth": tree_model.get_depth(),
                "tree_leaves": tree_model.get_n_leaves(),
                "tree_inner_qwk": tree_qwk,
                "tree_outer_qwk": tree_fold_qwk,
                "lgbm_outer_qwk": lgbm_fold_qwk,
                "qwk_delta_tree_minus_lgbm": tree_fold_qwk - lgbm_fold_qwk,
                "tree_accuracy": accuracy_score(y_valid, tree_pred),
                "lgbm_accuracy": accuracy_score(y_valid, lgbm_pred),
            }
        )
        print(
            f"fold {fold}/{OUTER_SPLITS}: tree QWK={tree_fold_qwk:.4f}, "
            f"LightGBM QWK={lgbm_fold_qwk:.4f}, tree={tree_params}",
            flush=True,
        )

    fold_results = pd.DataFrame(fold_rows)
    fold_results.to_csv(RESULTS / "single_tree_regressor_cv.csv", index=False, float_format="%.6f")
    summary = pd.DataFrame(
        [
            {
                "tree_nested_qwk_mean": fold_results["tree_outer_qwk"].mean(),
                "tree_nested_qwk_sd": fold_results["tree_outer_qwk"].std(ddof=0),
                "lgbm_nested_qwk_mean": fold_results["lgbm_outer_qwk"].mean(),
                "lgbm_nested_qwk_sd": fold_results["lgbm_outer_qwk"].std(ddof=0),
                "paired_qwk_delta_mean": fold_results["qwk_delta_tree_minus_lgbm"].mean(),
                "tree_folds_won": int((fold_results["qwk_delta_tree_minus_lgbm"] > 0).sum()),
                "tree_oof_qwk": qwk(y, tree_predictions),
                "lgbm_oof_qwk": qwk(y, lgbm_predictions),
                "tree_oof_accuracy": accuracy_score(y, tree_predictions),
                "tree_oof_balanced_accuracy": balanced_accuracy_score(y, tree_predictions),
                "tree_oof_macro_f1": f1_score(y, tree_predictions, average="macro", zero_division=0),
                "lgbm_oof_accuracy": accuracy_score(y, lgbm_predictions),
            }
        ]
    )
    summary.to_csv(RESULTS / "single_tree_regressor_summary.csv", index=False, float_format="%.6f")
    tree_counts, tree_percentages = confusion_tables(y, tree_predictions, labels)
    tree_counts.to_csv(RESULTS / "single_tree_regressor_confusion_counts.csv")
    tree_percentages.to_csv(RESULTS / "single_tree_regressor_confusion_pct.csv", float_format="%.2f")

    final_qwk, final_params, final_oof, final_thresholds = select_tree(X, y, labels, SEED)
    final_model = DecisionTreeRegressor(**final_params, random_state=SEED).fit(X, y)
    pd.DataFrame(
        {
            "boundary": [f"{low}/{high}" for low, high in zip(labels[:-1], labels[1:])],
            "threshold": final_thresholds,
        }
    ).to_csv(RESULTS / "single_tree_regressor_thresholds.csv", index=False, float_format="%.6f")
    leaves = leaf_rules(final_model, final_thresholds, labels)
    leaves["final_depth"] = final_model.get_depth()
    leaves.to_csv(RESULTS / "single_tree_regressor_leaves.csv", index=False, float_format="%.4f")
    test_pred = apply_thresholds(final_model.predict(test[FEATURES]), final_thresholds, labels)
    submission_path = write_submission(test[ID], test_pred, "single_tree")

    FIGURES.mkdir(exist_ok=True)
    width = max(18, final_model.get_n_leaves() * 0.5)
    height = max(10, final_model.get_depth() * 2.2)
    fig, ax = plt.subplots(figsize=(width, height))
    nodes = plot_tree(
        final_model,
        feature_names=FEATURES,
        filled=True,
        rounded=True,
        impurity=False,
        precision=2,
        fontsize=9,
        ax=ax,
    )
    # plot_tree draws nodes in node-id order; label each leaf with the class its score maps to.
    tree_ = final_model.tree_
    nodes = [n for n in nodes if "samples =" in n.get_text()]  # drop the True/False edge labels
    assert len(nodes) == tree_.node_count
    class_colors = {3: "#d73027", 4: "#fc8d59", 5: "#fee090", 6: "#e0f3f8", 7: "#91bfdb", 8: "#4575b4"}
    for node_id, annotation in enumerate(nodes):
        if tree_.children_left[node_id] != -1:
            continue
        leaf_class = int(apply_thresholds(tree_.value[node_id].ravel(), final_thresholds, labels)[0])
        annotation.set_text(annotation.get_text() + f"\n→ predict {leaf_class}")
        annotation.set_bbox(dict(boxstyle="round", facecolor=class_colors[leaf_class], edgecolor="black"))
        annotation.set_fontweight("bold")
        if leaf_class == 8:
            annotation.set_color("white")
    cuts = ", ".join(f"{b} {t:.2f}" for b, t in zip(
        [f"{lo}|{hi}" for lo, hi in zip(labels[:-1], labels[1:])], final_thresholds))
    ax.set_title(
        f"Single DecisionTreeRegressor: depth={final_model.get_depth()}, "
        f"leaves={final_model.get_n_leaves()}. Value = mean quality in the node; "
        f"leaf classes use the QWK cut points ({cuts}).",
        fontsize=12,
        pad=18,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "single_tree_regressor.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\nNested-CV summary:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nTree confusion matrix (% within each actual class):")
    print(tree_percentages.round(1).to_string())
    print(
        f"\nFinal tree parameters: {final_params}; depth={final_model.get_depth()}, "
        f"leaves={final_model.get_n_leaves()}, selection QWK={final_qwk:.4f} "
        f"(optimistic: OOF scores with thresholds and parameters fitted on them; use the nested-CV numbers)"
    )
    print(f"Wrote {submission_path}; test class counts: "
          f"{dict(zip(*np.unique(test_pred, return_counts=True)))}")
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
