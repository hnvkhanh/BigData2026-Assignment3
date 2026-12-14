"""E21: test the two strongest alcohol interactions with paired, nested CV.

Each feature pair is compared as:
    additive       original features plus singleton duplicate columns (no interactions)
    interaction    the duplicate alcohol/partner columns may interact
    shuffled       same interaction group, but the partner copy is permuted within each split

The original features remain available as singleton groups in all variants, so the shuffled control retains their
main effects. Thresholds are fitted using inner out-of-fold predictions from each outer training fold.

Writes results/alcohol_interactions.csv and results/alcohol_interactions_summary.csv.
Usage: python src/alcohol_interactions.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, SEED, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
PAIRS = {"pH": "pH", "citric_acid": "citric acid"}
SEEDS = [42, 0, 1, 2, 3, 4]
N_SPLITS = 5


def pair_frame(X, partner, shuffle=False, seed=0):
    """Keep original features intact and append pair-only copies for constrained interaction trees."""
    data = X.copy()
    data["alcohol_pair"] = X["alcohol"].to_numpy()
    partner_values = X[partner].to_numpy()
    if shuffle:
        partner_values = np.random.default_rng(seed).permutation(partner_values)
    data["partner_pair"] = partner_values
    return data


def interaction_constraints(kind):
    n_features = len(FEATURES) + 2
    if kind in ("interaction", "shuffled_control"):
        return [[i] for i in range(len(FEATURES))] + [[len(FEATURES), len(FEATURES) + 1]]
    return [[i] for i in range(n_features)]


def split_seed(seed, outer_i, inner_i, partner_i, offset):
    return 100000 * seed + 1000 * outer_i + 10 * inner_i + 2 * partner_i + offset


def score_variant(kind, partner, partner_i, seed, X, y, labels, outer):
    folds = []
    constraints = interaction_constraints(kind)

    for outer_i, (outer_train, outer_valid) in enumerate(outer):
        y_train = y[outer_train]
        inner = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + outer_i)
        inner_score = np.zeros(len(outer_train))

        for inner_i, (inner_train, inner_valid) in enumerate(inner.split(X.iloc[outer_train], y_train)):
            tr = outer_train[inner_train]
            va = outer_train[inner_valid]
            shuffle = kind == "shuffled_control"
            x_tr = pair_frame(
                X.iloc[tr], partner, shuffle=shuffle,
                seed=split_seed(seed, outer_i, inner_i, partner_i, 1),
            )
            x_va = pair_frame(
                X.iloc[va], partner, shuffle=shuffle,
                seed=split_seed(seed, outer_i, inner_i, partner_i, 2),
            )
            model = LGBMRegressor(
                n_estimators=800,
                **(LGBM_BASE | {"random_state": seed, "interaction_constraints": constraints}),
            )
            model.fit(x_tr, y[tr])
            inner_score[inner_valid] = model.predict(x_va)

        thresholds = fit_thresholds(y_train, inner_score, labels)
        shuffle = kind == "shuffled_control"
        x_train = pair_frame(
            X.iloc[outer_train], partner, shuffle=shuffle,
            seed=split_seed(seed, outer_i, N_SPLITS, partner_i, 1),
        )
        x_valid = pair_frame(
            X.iloc[outer_valid], partner, shuffle=shuffle,
            seed=split_seed(seed, outer_i, N_SPLITS, partner_i, 2),
        )
        model = LGBMRegressor(
            n_estimators=800,
            **(LGBM_BASE | {"random_state": seed, "interaction_constraints": constraints}),
        )
        model.fit(x_train, y_train)
        validation_score = model.predict(x_valid)
        pred = apply_thresholds(validation_score, thresholds, labels)
        fold_qwk = qwk(y[outer_valid], pred)
        folds.append(fold_qwk)

    return np.asarray(folds)


def summarize(results):
    summaries = []
    for pair in PAIRS:
        subset = results[results["pair"] == pair].set_index(["variant", "seed"])
        baseline = subset.loc["additive"]
        interaction = subset.loc["interaction"]
        control = subset.loc["shuffled_control"]
        control_delta = interaction["qwk"] - control["qwk"]
        control_fold_deltas = np.concatenate([
            interaction[f"fold{i}"].to_numpy() - control[f"fold{i}"].to_numpy()
            for i in range(N_SPLITS)
        ])

        for variant in ("interaction", "shuffled_control"):
            comparison = subset.loc[variant]
            delta = comparison["qwk"] - baseline["qwk"]
            fold_deltas = np.concatenate([
                comparison[f"fold{i}"].to_numpy() - baseline[f"fold{i}"].to_numpy()
                for i in range(N_SPLITS)
            ])
            summaries.append({
                "pair": pair,
                "variant": variant,
                "qwk_mean": comparison["qwk"].mean(),
                "qwk_sd_across_seeds": comparison["qwk"].std(ddof=1),
                "vs_additive_mean": delta.mean(),
                "vs_additive_sd_across_seeds": delta.std(ddof=1),
                "seeds_improved_vs_additive": int((delta > 0).sum()),
                "folds_improved_vs_additive": int((fold_deltas > 0).sum()),
                "fold_comparisons": len(fold_deltas),
                "interaction_minus_shuffled_mean": control_delta.mean() if variant == "interaction" else np.nan,
                "interaction_minus_shuffled_sd": control_delta.std(ddof=1) if variant == "interaction" else np.nan,
                "seeds_interaction_beats_shuffled": int((control_delta > 0).sum()) if variant == "interaction" else np.nan,
                "folds_interaction_beats_shuffled": int((control_fold_deltas > 0).sum())
                if variant == "interaction" else np.nan,
            })
    return pd.DataFrame(summaries)


def run():
    started = time.time()
    train, _ = load_data()
    X = train[FEATURES]
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=2026).split(X, y))

    rows = []
    for partner_i, (pair, partner) in enumerate(PAIRS.items()):
        for seed in SEEDS:
            for kind in ("additive", "interaction", "shuffled_control"):
                print(f"pair={pair} seed={seed} variant={kind}", flush=True)
                fold_scores = score_variant(kind, partner, partner_i, seed, X, y, labels, outer)
                rows.append({
                    "pair": pair,
                    "variant": kind,
                    "seed": seed,
                    "qwk": fold_scores.mean(),
                    **{f"fold{i}": value for i, value in enumerate(fold_scores)},
                })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "alcohol_interactions.csv", index=False)
    summary = summarize(results)
    summary.to_csv(RESULTS / "alcohol_interactions_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"Saved results in {time.time() - started:.1f}s")


if __name__ == "__main__":
    run()
