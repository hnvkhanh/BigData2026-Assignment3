"""E20: separate class 5 first, then route the remaining groups using alcohol and total sulfur dioxide.

The class groups and feature-based branches are the same as E19:
    A = {3, 4, 6}, B = {7, 8}, C = {5}

Stage 1 uses alcohol only to separate C from A/B. Stage 2 sees alcohol and total sulfur dioxide and separates A from
B, but is used only for wines routed out of C. The A/B feature-based branches then classify classes as in E19.
The reference is a single-stage LightGBM classifier on all features.

Every model is evaluated with 5-fold stratified CV, with 3 LightGBM seeds. No stage sees its validation labels.

Writes results/hierarchical_sulfur.csv, hierarchical_sulfur_summary.csv, hierarchical_sulfur_recall.csv and
hierarchical_sulfur_stages.csv.
Usage:  python src/hierarchical_sulfur.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, TARGET, load_data, qwk  # noqa: E402
from hierarchical import (  # noqa: E402
    CLASSES,
    GROUP_A,
    GROUP_A_REST,
    GROUP_B,
    N_SPLITS,
    SEEDS,
    classifier,
    group_codes,
    predict_branches,
)

RESULTS = ROOT / "results"
AB_ROUTER_FEATURES = ["alcohol", "total sulfur dioxide"]


def predict_hierarchy_sulfur(X_train, y_train, X_valid, seed):
    """Fit the two-stage router and branch models on one fold, then predict the held-out rows."""
    groups = group_codes(y_train)
    c_router = classifier(seed).fit(X_train[["alcohol"]], (groups == 2).astype(int))
    c_route = c_router.predict(X_valid[["alcohol"]]).astype(int)

    ab_train = groups != 2
    ab_router = classifier(seed).fit(X_train.loc[ab_train, AB_ROUTER_FEATURES], groups[ab_train])
    routed = np.full(len(X_valid), 2, dtype=int)
    not_c = np.flatnonzero(c_route == 0)
    if len(not_c):
        routed[not_c] = ab_router.predict(X_valid.iloc[not_c][AB_ROUTER_FEATURES]).astype(int)

    pred, a_is_three, a_four_six, b_seven_eight = predict_branches(
        X_train, y_train, X_valid, routed, seed
    )
    return pred, routed, c_router, ab_router, a_is_three, a_four_six, b_seven_eight


def run():
    started = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    outer = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=2026).split(X, y))
    rows, recall_rows, stage_rows = [], [], []

    for seed in SEEDS:
        pred = np.empty(len(y), dtype=int)
        pred_single = np.empty(len(y), dtype=int)
        routed = np.empty(len(y), dtype=int)
        c_stage_pred = np.empty(len(y), dtype=int)
        ab_stage_pred = np.full(len(y), -1, dtype=int)
        a3_pred = np.full(len(y), -1, dtype=int)
        a46_pred = np.full(len(y), -1, dtype=int)
        b78_pred = np.full(len(y), -1, dtype=int)
        fold_scores = {"hierarchical_sulfur": [], "single_clf": []}

        for fold, (tr, va) in enumerate(outer, start=1):
            X_tr, X_va = X.iloc[tr], X.iloc[va]
            y_tr, y_va = y[tr], y[va]
            (pred[va], routed[va], c_router, ab_router, a3_model, a46_model,
             b78_model) = predict_hierarchy_sulfur(X_tr, y_tr, X_va, seed)
            c_stage_pred[va] = c_router.predict(X_va[["alcohol"]]).astype(int)

            group_valid = group_codes(y_va)
            in_ab = group_valid != 2
            ab_stage_pred[va[in_ab]] = ab_router.predict(X_va.loc[in_ab, AB_ROUTER_FEATURES]).astype(int)

            single = classifier(seed).fit(X_tr, y_tr)
            pred_single[va] = single.predict(X_va).astype(int)

            in_a = np.isin(y_va, GROUP_A)
            in_a_rest = np.isin(y_va, GROUP_A_REST)
            in_b = np.isin(y_va, GROUP_B)
            a3_pred[va[in_a]] = a3_model.predict(X_va.loc[in_a]).astype(int)
            a46_pred[va[in_a_rest]] = a46_model.predict(X_va.loc[in_a_rest]).astype(int)
            b78_pred[va[in_b]] = b78_model.predict(X_va.loc[in_b]).astype(int)

            fold_scores["hierarchical_sulfur"].append(qwk(y_va, pred[va]))
            fold_scores["single_clf"].append(qwk(y_va, pred_single[va]))
            print(f"seed {seed:2d} fold {fold}: hierarchy QWK "
                  f"{fold_scores['hierarchical_sulfur'][-1]:.4f}, "
                  f"single classifier QWK {fold_scores['single_clf'][-1]:.4f}")

        for model_name, predictions in (("hierarchical_sulfur", pred), ("single_clf", pred_single)):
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
        in_ab = group_true != 2
        in_a = np.isin(y, GROUP_A)
        in_a_rest = np.isin(y, GROUP_A_REST)
        in_b = np.isin(y, GROUP_B)
        c_true = (group_true == 2).astype(int)
        stage_rows.append({
            "seed": seed,
            "c_vs_ab_accuracy": accuracy_score(c_true, c_stage_pred),
            "c_recall": recall_score(c_true, c_stage_pred, zero_division=0),
            "c_precision": precision_score(c_true, c_stage_pred, zero_division=0),
            "ab_router_accuracy": accuracy_score(group_true[in_ab], ab_stage_pred[in_ab]),
            "ab_router_recall_A": (ab_stage_pred[group_true == 0] == 0).mean(),
            "ab_router_recall_B": (ab_stage_pred[group_true == 1] == 1).mean(),
            "a_3_vs_4_6_accuracy": accuracy_score((y[in_a] == 3).astype(int), a3_pred[in_a]),
            "a_3_recall": (a3_pred[y == 3] == 1).mean(),
            "a_3_precision": precision_score((y[in_a] == 3).astype(int), a3_pred[in_a], zero_division=0),
            "a_4_vs_6_accuracy": accuracy_score(y[in_a_rest], a46_pred[in_a_rest]),
            "a_4_recall": (a46_pred[y == 4] == 4).mean(),
            "a_6_recall": (a46_pred[y == 6] == 6).mean(),
            "b_7_vs_8_accuracy": accuracy_score(y[in_b], b78_pred[in_b]),
            "b_7_recall": (b78_pred[y == 7] == 7).mean(),
            "b_8_recall": (b78_pred[y == 8] == 8).mean(),
        })
        for model_name, predictions in (("hierarchical_sulfur", pred), ("single_clf", pred_single)):
            recall_rows.extend(
                {"model": model_name, "seed": seed, "quality": int(c),
                 "recall": float((predictions[y == c] == c).mean())}
                for c in CLASSES
            )
        print(f"seed {seed}: completed all folds ({time.time() - started:.0f}s)")

    RESULTS.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "hierarchical_sulfur.csv", index=False, float_format="%.6f")

    numeric = [c for c in results.columns if c not in ("model", "seed")]
    summary = results.groupby("model", sort=False)[numeric].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary["seeds"] = results.groupby("model", sort=False)["seed"].nunique()
    summary.reset_index().to_csv(RESULTS / "hierarchical_sulfur_summary.csv", index=False, float_format="%.6f")

    recalls = pd.DataFrame(recall_rows).groupby(["model", "quality"])["recall"].mean().unstack()
    recalls.columns = [int(c) for c in recalls.columns]
    recalls.reset_index().to_csv(RESULTS / "hierarchical_sulfur_recall.csv", index=False, float_format="%.6f")

    stages = pd.DataFrame(stage_rows).drop(columns="seed")
    stage_summary = stages.agg(["mean", "std"]).T.rename_axis("stage").reset_index()
    stage_summary = stage_summary.rename(columns={"mean": "mean_value", "std": "sd_across_seeds"})
    stage_summary.to_csv(RESULTS / "hierarchical_sulfur_stages.csv", index=False, float_format="%.6f")

    print("\nCV results:")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].round(4).to_string())
    print("\nStage diagnostics:")
    print(stage_summary.round(4).to_string(index=False))
    print(f"\ndone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    run()
