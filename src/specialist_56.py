"""E24: refine six-class predictions with a class-5-vs-6 specialist.

The first LightGBM classifier is trained on all quality classes. A second LightGBM classifier is trained only on
true class-5 and class-6 wines. At prediction time, the specialist replaces the first model's label only when that
first prediction is 5 or 6; all other predictions are kept unchanged.

Both stages are fitted within each held-out fold. The specialist uses its default binary decision threshold (0.5).
The reference is the same six-class classifier without the specialist.

Writes results/specialist_56.csv and results/specialist_56_summary.csv.
Usage: python src/specialist_56.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, TARGET, load_data, qwk  # noqa: E402
from hierarchical import CLASSES, N_SPLITS, classifier  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = [42, 0, 1, 2, 3, 4]
SPECIALIST_CLASSES = (5, 6)


def evaluate_seed(X, y, outer, seed):
    baseline = np.empty(len(y), dtype=int)
    refined = np.empty(len(y), dtype=int)
    sent_to_specialist = np.zeros(len(y), dtype=bool)
    baseline_fold_qwk = []
    refined_fold_qwk = []

    for fold, (train_idx, valid_idx) in enumerate(outer):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y[train_idx], y[valid_idx]

        all_class_model = classifier(seed).fit(X_train, y_train)
        first_prediction = all_class_model.predict(X_valid).astype(int)
        final_prediction = first_prediction.copy()
        route = np.isin(first_prediction, SPECIALIST_CLASSES)

        is_56 = np.isin(y_train, SPECIALIST_CLASSES)
        specialist = classifier(seed).fit(X_train.loc[is_56], y_train[is_56])
        if route.any():
            final_prediction[route] = specialist.predict(X_valid.iloc[np.flatnonzero(route)]).astype(int)

        baseline[valid_idx] = first_prediction
        refined[valid_idx] = final_prediction
        sent_to_specialist[valid_idx] = route
        baseline_fold_qwk.append(qwk(y_valid, first_prediction))
        refined_fold_qwk.append(qwk(y_valid, final_prediction))
        print(
            f"seed {seed:2d} fold {fold + 1}: global={baseline_fold_qwk[-1]:.4f}, "
            f"specialist={refined_fold_qwk[-1]:.4f}, routed={route.mean():.1%}",
            flush=True,
        )

    actual_56 = np.isin(y, SPECIALIST_CLASSES)
    routed_actual_56 = sent_to_specialist & actual_56
    gate_precision = float(actual_56[sent_to_specialist].mean())
    gate_recall = float(sent_to_specialist[actual_56].mean())
    specialist_rows = {
        "route_coverage": float(sent_to_specialist.mean()),
        "gate_precision_56": gate_precision,
        "gate_recall_56": gate_recall,
        "baseline_accuracy_on_routed_true_56": float((baseline[routed_actual_56] == y[routed_actual_56]).mean()),
        "specialist_accuracy_on_routed_true_56": float((refined[routed_actual_56] == y[routed_actual_56]).mean()),
        "specialist_change_rate_on_routed": float((refined[sent_to_specialist] != baseline[sent_to_specialist]).mean()),
    }

    rows = []
    for method, pred, fold_scores in (
        ("global_classifier", baseline, baseline_fold_qwk),
        ("specialist_override", refined, refined_fold_qwk),
    ):
        row = {
            "method": method,
            "seed": seed,
            "qwk": float(np.mean(fold_scores)),
            "qwk_sd_over_folds": float(np.std(fold_scores)),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            **{f"recall_{quality}": float(np.mean(pred[y == quality] == quality)) for quality in CLASSES},
            **{f"fold{i}": value for i, value in enumerate(fold_scores)},
        }
        if method == "specialist_override":
            row.update(specialist_rows)
        rows.append(row)
    return rows


def summarize(results):
    baseline = results[results.method == "global_classifier"].set_index("seed")
    summary_rows = []
    for method in ("global_classifier", "specialist_override"):
        subset = results[results.method == method].set_index("seed")
        delta = subset["qwk"] - baseline["qwk"]
        row = {
            "method": method,
            "qwk_mean": subset["qwk"].mean(),
            "qwk_sd_across_seeds": subset["qwk"].std(ddof=1),
            "vs_global_qwk_mean": delta.mean(),
            "vs_global_qwk_sd_across_seeds": delta.std(ddof=1) if method != "global_classifier" else np.nan,
            "seeds_improved_vs_global": int((delta > 0).sum()) if method != "global_classifier" else np.nan,
            "folds_improved_vs_global": sum(
                int((subset[f"fold{i}"] > baseline[f"fold{i}"]).sum()) for i in range(N_SPLITS)
            ) if method != "global_classifier" else np.nan,
            "accuracy_mean": subset["accuracy"].mean(),
            "balanced_accuracy_mean": subset["balanced_accuracy"].mean(),
            **{f"recall_{quality}_mean": subset[f"recall_{quality}"].mean() for quality in CLASSES},
        }
        for metric in (
            "route_coverage",
            "gate_precision_56",
            "gate_recall_56",
            "baseline_accuracy_on_routed_true_56",
            "specialist_accuracy_on_routed_true_56",
            "specialist_change_rate_on_routed",
        ):
            row[f"{metric}_mean"] = subset[metric].mean() if metric in subset.columns else np.nan
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def run():
    started = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    outer = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=2026).split(X, y))

    rows = []
    for seed in SEEDS:
        rows.extend(evaluate_seed(X, y, outer, seed))
        print(f"seed {seed}: completed all folds ({time.time() - started:.0f}s)", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "specialist_56.csv", index=False, float_format="%.6f")
    summary = summarize(results)
    summary.to_csv(RESULTS / "specialist_56_summary.csv", index=False, float_format="%.6f")
    print("\nCV summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nDone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    run()
