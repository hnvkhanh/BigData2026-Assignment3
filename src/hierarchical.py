"""E19: alcohol-only routing followed by feature-based class decisions.

The top-level model uses alcohol only to route each wine into disjoint groups:
    A = {3, 4, 6}, B = {7, 8}, C = {5}

The A branch first predicts class 3 vs {4, 6}, then separates 4 from 6. The B branch separates 7 from 8; C
predicts 5. All branch classifiers use the 11 features. A single-stage, all-feature LightGBM classifier is the
direct-classification reference.

Every model is evaluated with 5-fold stratified CV. The held-out fold is routed through the whole cascade; no
stage sees its validation labels. Three LightGBM seeds are used.

Writes results/hierarchical.csv, hierarchical_summary.csv, hierarchical_recall.csv and hierarchical_stages.csv.
Usage:  python src/hierarchical.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
CLASSES = np.array([3, 4, 5, 6, 7, 8])
GROUP_A, GROUP_B, GROUP_C = (3, 4, 6), (7, 8), (5,)
GROUP_A_REST = (4, 6)
SEEDS = [42, 0, 1]
N_SPLITS = 5


def group_codes(y):
    """Map every quality to exactly one top-level group: A=0, B=1, C=2."""
    y = np.asarray(y)
    codes = np.full(len(y), -1, dtype=int)
    codes[np.isin(y, GROUP_A)] = 0
    codes[np.isin(y, GROUP_B)] = 1
    codes[np.isin(y, GROUP_C)] = 2
    if np.any(codes < 0):
        raise ValueError(f"Unassigned quality classes: {np.unique(y[codes < 0]).tolist()}")
    return codes


def classifier(seed):
    return LGBMClassifier(n_estimators=600, **(LGBM_BASE | {"random_state": seed}))


def branch_classifier(seed):
    """Allow smaller leaves for the rare-class branches (class 3 has only 87 training rows)."""
    return LGBMClassifier(n_estimators=600, **(LGBM_BASE | {"random_state": seed, "min_child_samples": 20}))


def predict_branches(X_train, y_train, X_valid, routed, seed):
    """Fit feature-based branch models and predict rows already assigned to A, B, or C."""
    pred = np.empty(len(X_valid), dtype=int)

    in_a = np.isin(y_train, GROUP_A)
    a_is_three = branch_classifier(seed).fit(X_train.loc[in_a], (y_train[in_a] == 3).astype(int))
    a_rest = in_a & np.isin(y_train, GROUP_A_REST)
    a_four_six = branch_classifier(seed).fit(X_train.loc[a_rest], y_train[a_rest])

    in_b = np.isin(y_train, GROUP_B)
    b_seven_eight = branch_classifier(seed).fit(X_train.loc[in_b], y_train[in_b])

    mask_a = routed == 0
    if mask_a.any():
        ix_a = np.flatnonzero(mask_a)
        is_three = a_is_three.predict(X_valid.iloc[ix_a]).astype(bool)
        pred[ix_a[is_three]] = 3
        ix_rest = ix_a[~is_three]
        if len(ix_rest):
            pred[ix_rest] = a_four_six.predict(X_valid.iloc[ix_rest]).astype(int)

    mask_b = routed == 1
    if mask_b.any():
        pred[mask_b] = b_seven_eight.predict(X_valid.iloc[mask_b]).astype(int)

    pred[routed == 2] = 5
    return pred, a_is_three, a_four_six, b_seven_eight


def predict_hierarchy(X_train, y_train, X_valid, seed):
    """Fit the alcohol-only three-group router and its feature-based branch models."""
    groups = group_codes(y_train)
    router = classifier(seed).fit(X_train[["alcohol"]], groups)
    routed = router.predict(X_valid[["alcohol"]]).astype(int)
    pred, a_is_three, a_four_six, b_seven_eight = predict_branches(
        X_train, y_train, X_valid, routed, seed
    )
    return pred, routed, a_is_three, a_four_six, b_seven_eight


def run():
    started = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    outer = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=2026).split(X, y))
    rows, recall_rows, stage_rows = [], [], []

    for seed in SEEDS:
        pred = np.empty(len(y), dtype=int)
        pred_single = np.empty(len(y), dtype=int)
        router_pred = np.empty(len(y), dtype=int)
        a3_pred = np.full(len(y), -1, dtype=int)
        a46_pred = np.full(len(y), -1, dtype=int)
        b78_pred = np.full(len(y), -1, dtype=int)
        fold_scores = {"hierarchical": [], "single_clf": []}

        for fold, (tr, va) in enumerate(outer, start=1):
            X_tr, X_va = X.iloc[tr], X.iloc[va]
            y_tr, y_va = y[tr], y[va]
            (pred[va], router_pred[va], a3_model, a46_model,
             b78_model) = predict_hierarchy(X_tr, y_tr, X_va, seed)

            single = classifier(seed).fit(X_tr, y_tr)
            pred_single[va] = single.predict(X_va).astype(int)

            in_a = np.isin(y_va, GROUP_A)
            in_a46 = np.isin(y_va, GROUP_A_REST)
            in_b = np.isin(y_va, GROUP_B)
            a3_pred[va[in_a]] = a3_model.predict(X_va.loc[in_a]).astype(int)
            a46_pred[va[in_a46]] = a46_model.predict(X_va.loc[in_a46]).astype(int)
            b78_pred[va[in_b]] = b78_model.predict(X_va.loc[in_b]).astype(int)
            fold_scores["hierarchical"].append(qwk(y_va, pred[va]))
            fold_scores["single_clf"].append(qwk(y_va, pred_single[va]))
            print(f"seed {seed:2d} fold {fold}: hierarchy QWK {fold_scores['hierarchical'][-1]:.4f}, "
                  f"single classifier QWK {fold_scores['single_clf'][-1]:.4f}")

        for model_name, predictions in (("hierarchical", pred), ("single_clf", pred_single)):
            recalls = [(predictions[y == c] == c).mean() for c in CLASSES]
            rows.append({
                "model": model_name,
                "seed": seed,
                "qwk": np.mean(fold_scores[model_name]),
                "qwk_sd_over_folds": np.std(fold_scores[model_name]),
                "accuracy": accuracy_score(y, predictions),
                "balanced_accuracy": balanced_accuracy_score(y, predictions),
                "macro_f1": f1_score(y, predictions, labels=CLASSES, average="macro", zero_division=0),
                **{f"recall_{c}": r for c, r in zip(CLASSES, recalls)},
            })

        group_true = group_codes(y)
        stage_rows.append({
            "seed": seed,
            "router_accuracy": accuracy_score(group_true, router_pred),
            "router_recall_A": (router_pred[group_true == 0] == 0).mean(),
            "router_recall_B": (router_pred[group_true == 1] == 1).mean(),
            "router_recall_C": (router_pred[group_true == 2] == 2).mean(),
            "a_3_vs_4_6_accuracy": accuracy_score((y[np.isin(y, [3, 4, 6])] == 3).astype(int),
                                                   a3_pred[np.isin(y, [3, 4, 6])]),
            "a_3_recall": (a3_pred[y == 3] == 1).mean(),
            "a_3_precision": precision_score((y[np.isin(y, [3, 4, 6])] == 3).astype(int),
                                               a3_pred[np.isin(y, [3, 4, 6])], zero_division=0),
            "a_4_vs_6_accuracy": accuracy_score(y[np.isin(y, [4, 6])], a46_pred[np.isin(y, [4, 6])]),
            "a_4_recall": (a46_pred[y == 4] == 4).mean(),
            "a_6_recall": (a46_pred[y == 6] == 6).mean(),
            "b_7_vs_8_accuracy": accuracy_score(y[np.isin(y, [7, 8])], b78_pred[np.isin(y, [7, 8])]),
            "b_7_recall": (b78_pred[y == 7] == 7).mean(),
            "b_8_recall": (b78_pred[y == 8] == 8).mean(),
        })
        for model_name, predictions in (("hierarchical", pred), ("single_clf", pred_single)):
            recall_rows.extend(
                {"model": model_name, "seed": seed, "quality": int(c),
                 "recall": float((predictions[y == c] == c).mean())}
                for c in CLASSES
            )
        print(f"seed {seed}: completed all folds ({time.time() - started:.0f}s)")

    RESULTS.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "hierarchical.csv", index=False, float_format="%.6f")

    numeric = [c for c in results.columns if c not in ("model", "seed")]
    summary = results.groupby("model", sort=False)[numeric].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary["seeds"] = results.groupby("model", sort=False)["seed"].nunique()
    summary.reset_index().to_csv(RESULTS / "hierarchical_summary.csv", index=False, float_format="%.6f")

    recalls = pd.DataFrame(recall_rows).groupby(["model", "quality"])["recall"].mean().unstack()
    recalls.columns = [int(c) for c in recalls.columns]
    recalls.reset_index().to_csv(RESULTS / "hierarchical_recall.csv", index=False, float_format="%.6f")

    stages = pd.DataFrame(stage_rows).drop(columns="seed")
    stage_summary = stages.agg(["mean", "std"]).T.rename_axis("stage").reset_index()
    stage_summary = stage_summary.rename(columns={"mean": "mean_value", "std": "sd_across_seeds"})
    stage_summary.to_csv(RESULTS / "hierarchical_stages.csv", index=False, float_format="%.6f")

    print("\nCV results:")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].round(4).to_string())
    print("\nStage diagnostics:")
    print(stage_summary.round(4).to_string(index=False))
    print(f"\ndone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    run()
