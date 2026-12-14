"""E25: predict quality 5 versus all other quality classes.

Fits a binary LightGBM classifier on all 11 features with stratified five-fold
out-of-fold predictions. The default 0.5 probability threshold is used without
tuning; the row percentages show where each true quality class is predicted.

Writes results/class5_vs_rest.csv and results/class5_vs_rest_summary.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, load_data  # noqa: E402

RESULTS = ROOT / "results"
SEED = 42
N_SPLITS = 5
N_ESTIMATORS = 400
POSITIVE_THRESHOLD = 0.5


def out_of_fold_probabilities(X, target):
    probabilities = np.zeros(len(target), dtype=float)
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    params = dict(LGBM_BASE, min_child_samples=20)
    for fold, (train_idx, valid_idx) in enumerate(folds.split(X, target), start=1):
        model = LGBMClassifier(n_estimators=N_ESTIMATORS, **params)
        model.fit(X.iloc[train_idx], target[train_idx])
        probabilities[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        print(f"fold {fold}/{N_SPLITS} complete", flush=True)
    return probabilities


def class_distribution_table(y, predicted_class5, classes):
    counts = pd.crosstab(
        pd.Series(y, name="actual_quality"),
        pd.Series(predicted_class5, name="predicted_class5"),
    ).reindex(index=classes, columns=[0, 1], fill_value=0)
    percentages = counts.div(counts.sum(axis=1), axis=0).mul(100)
    table = pd.DataFrame(
        {
            "actual_quality": classes,
            "n": counts.sum(axis=1).to_numpy(),
            "predicted_not_5_count": counts[0].to_numpy(),
            "predicted_5_count": counts[1].to_numpy(),
            "predicted_not_5_pct": percentages[0].to_numpy(),
            "predicted_5_pct": percentages[1].to_numpy(),
        }
    )
    return table


def main():
    started = time.time()
    train, _ = load_data()
    X = train[FEATURES]
    y = train[TARGET].to_numpy()
    binary_target = (y == 5).astype(int)
    classes = np.sort(np.unique(y))

    probabilities = out_of_fold_probabilities(X, binary_target)
    predicted_class5 = (probabilities >= POSITIVE_THRESHOLD).astype(int)
    table = class_distribution_table(y, predicted_class5, classes)
    summary = pd.DataFrame(
        [
            {
                "roc_auc": roc_auc_score(binary_target, probabilities),
                "accuracy": accuracy_score(binary_target, predicted_class5),
                "class5_precision": precision_score(binary_target, predicted_class5, zero_division=0),
                "class5_recall": recall_score(binary_target, predicted_class5, zero_division=0),
                "class5_f1": f1_score(binary_target, predicted_class5, zero_division=0),
                "threshold": POSITIVE_THRESHOLD,
                "n_splits": N_SPLITS,
                "seed": SEED,
            }
        ]
    )

    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "class5_vs_rest.csv", index=False, float_format="%.4f")
    summary.to_csv(RESULTS / "class5_vs_rest_summary.csv", index=False, float_format="%.4f")

    display = table.set_index("actual_quality")[["predicted_not_5_pct", "predicted_5_pct"]]
    print("\nOut-of-fold predictions by actual quality (% of each row):")
    print(display.round(1).to_string())
    print("\nBinary class-5 metrics:")
    print(summary.round(4).to_string(index=False))
    print(f"\nDone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
