"""Compare the UCI red-wine data with the competition's synthetic train/test data.

The comparison is descriptive: feature distributions, quality balance, feature-quality correlations, and
feature-feature correlations. It does not combine the datasets or use UCI rows for model training.

Writes results/original_vs_competition_*.csv.
Usage: python src/compare_original_data.py
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, ROOT, TARGET, load_data  # noqa: E402

RESULTS = ROOT / "results"
ORIGINAL_PATH = ROOT / "data" / "uci_original" / "winequality-red.csv"


def compare():
    original = pd.read_csv(ORIGINAL_PATH, sep=";")
    competition_train, competition_test = load_data()
    original[TARGET] = original[TARGET].astype(int)
    competition_train[TARGET] = competition_train[TARGET].astype(int)

    frames = {
        "UCI red": original,
        "Competition train": competition_train,
        "Competition test": competition_test,
    }
    original_keys = pd.MultiIndex.from_frame(original[FEATURES].drop_duplicates())
    summary_rows = []
    for name, frame in frames.items():
        features = frame[FEATURES]
        summary_rows.append({
            "dataset": name,
            "rows": len(frame),
            "input_features": len(FEATURES),
            "missing_feature_values": int(features.isna().sum().sum()),
            "duplicate_feature_rows": int(features.duplicated().sum()),
            "unique_feature_vectors": int(features.drop_duplicates().shape[0]),
            "exact_unique_feature_vectors_shared_with_uci": int(
                original_keys.intersection(pd.MultiIndex.from_frame(features.drop_duplicates())).size
            ),
            "quality_labels_available": TARGET in frame.columns,
        })
    summary = pd.DataFrame(summary_rows)

    quality_classes = sorted(set(original[TARGET]) | set(competition_train[TARGET]))
    quality = pd.DataFrame({"quality": quality_classes})
    for name, frame in (("uci_red", original), ("competition_train", competition_train)):
        counts = frame[TARGET].value_counts()
        quality[f"{name}_count"] = quality["quality"].map(counts).fillna(0).astype(int)
        quality[f"{name}_share"] = quality[f"{name}_count"] / len(frame)

    feature_rows = []
    for feature in FEATURES:
        uci = original[feature].to_numpy()
        train = competition_train[feature].to_numpy()
        test = competition_test[feature].to_numpy()
        uci_sd = original[feature].std(ddof=1)
        uci_iqr = np.subtract(*np.percentile(uci, [75, 25]))
        feature_rows.append({
            "feature": feature,
            "uci_mean": np.mean(uci),
            "uci_sd": uci_sd,
            "competition_train_mean": np.mean(train),
            "competition_train_sd": competition_train[feature].std(ddof=1),
            "competition_test_mean": np.mean(test),
            "competition_test_sd": competition_test[feature].std(ddof=1),
            # SD ratios are sensitive to the UCI tails; the IQR ratio is the robust version.
            "train_sd_ratio_to_uci": competition_train[feature].std(ddof=1) / uci_sd,
            "train_iqr_ratio_to_uci": np.subtract(*np.percentile(train, [75, 25])) / uci_iqr,
            "train_mean_shift_in_uci_sd": (np.mean(train) - np.mean(uci)) / uci_sd,
            "test_mean_shift_in_uci_sd": (np.mean(test) - np.mean(uci)) / uci_sd,
            "train_wasserstein_in_uci_sd": wasserstein_distance(uci, train) / uci_sd,
            "test_wasserstein_in_uci_sd": wasserstein_distance(uci, test) / uci_sd,
            "train_ks_statistic": ks_2samp(uci, train).statistic,
            "test_ks_statistic": ks_2samp(uci, test).statistic,
            "competition_train_test_ks_statistic": ks_2samp(train, test).statistic,
        })
    feature_distributions = pd.DataFrame(feature_rows).sort_values(
        "train_wasserstein_in_uci_sd", ascending=False
    )

    quality_correlation_rows = []
    for feature in FEATURES:
        uci_rho = spearmanr(original[feature], original[TARGET]).statistic
        competition_rho = spearmanr(competition_train[feature], competition_train[TARGET]).statistic
        quality_correlation_rows.append({
            "feature": feature,
            "uci_spearman_with_quality": uci_rho,
            "competition_spearman_with_quality": competition_rho,
            "competition_minus_uci": competition_rho - uci_rho,
            "sign_changed": bool(np.sign(uci_rho) != np.sign(competition_rho)),
        })
    quality_correlations = pd.DataFrame(quality_correlation_rows)
    quality_correlations["absolute_change"] = quality_correlations["competition_minus_uci"].abs()
    quality_correlations = quality_correlations.sort_values("absolute_change", ascending=False)

    uci_corr = original[FEATURES].corr()
    competition_corr = competition_train[FEATURES].corr()
    feature_correlation_rows = []
    for first, second in combinations(FEATURES, 2):
        uci_r = uci_corr.loc[first, second]
        competition_r = competition_corr.loc[first, second]
        feature_correlation_rows.append({
            "feature_a": first,
            "feature_b": second,
            "uci_pearson": uci_r,
            "competition_pearson": competition_r,
            "competition_minus_uci": competition_r - uci_r,
        })
    feature_correlations = pd.DataFrame(feature_correlation_rows)
    feature_correlations["absolute_change"] = feature_correlations["competition_minus_uci"].abs()
    feature_correlations = feature_correlations.sort_values("absolute_change", ascending=False)

    RESULTS.mkdir(exist_ok=True)
    outputs = {
        "original_vs_competition_summary.csv": summary,
        "original_vs_competition_quality.csv": quality,
        "original_vs_competition_features.csv": feature_distributions,
        "original_vs_competition_quality_correlations.csv": quality_correlations,
        "original_vs_competition_feature_correlations.csv": feature_correlations,
    }
    for filename, frame in outputs.items():
        frame.to_csv(RESULTS / filename, index=False)

    print("Dataset summary:")
    print(summary.to_string(index=False))
    print("\nQuality counts and shares:")
    print(quality.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLargest feature-distribution shifts:")
    print(feature_distributions.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLargest changes in feature-quality Spearman correlation:")
    print(quality_correlations.head(6).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLargest changes in feature-feature Pearson correlation:")
    print(feature_correlations.head(6).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    compare()
