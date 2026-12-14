"""E23: replace E19/E20 branch classifiers with thresholds on one shared regression score.

Compare global QWK thresholds with group-specific thresholds after the existing E19 and E20 routers. Only one
all-feature LightGBM regressor produces quality scores; the routers assign A={3,4,6}, B={7,8}, C={5}. No
class-specific branch models are trained.

Thresholds are tuned jointly for global QWK using inner out-of-fold scores and router assignments within each outer
training fold. This keeps both score-model and router predictions out of sample for threshold fitting.

Writes results/hierarchical_thresholds.csv and results/hierarchical_thresholds_summary.csv.
Usage: python src/hierarchical_thresholds.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import (  # noqa: E402
    FEATURES,
    ROOT,
    SEED,
    TARGET,
    apply_thresholds,
    fit_thresholds,
    load_data,
    qwk,
    qwk_fast,
)
from hierarchical import (  # noqa: E402
    CLASSES,
    GROUP_A,
    GROUP_B,
    GROUP_C,
    N_SPLITS,
    classifier,
    group_codes,
)

RESULTS = ROOT / "results"
SEEDS = [42, 0, 1, 2, 3, 4]
AB_ROUTER_FEATURES = ["alcohol", "total sulfur dioxide"]


def fit_predict_regressor(X_train, y_train, X_eval, seed):
    model = LGBMRegressor(
        n_estimators=800,
        **(LGBM_BASE | {"random_state": seed}),
    ).fit(X_train, y_train)
    return model.predict(X_eval)


def fit_predict_e19_router(X_train, y_train, X_eval, seed):
    model = classifier(seed).fit(X_train[["alcohol"]], group_codes(y_train))
    return model.predict(X_eval[["alcohol"]]).astype(int)


def fit_predict_e20_router(X_train, y_train, X_eval, seed):
    groups = group_codes(y_train)
    c_router = classifier(seed).fit(X_train[["alcohol"]], (groups == 2).astype(int))
    ab_mask = groups != 2
    ab_router = classifier(seed).fit(
        X_train.loc[ab_mask, AB_ROUTER_FEATURES], groups[ab_mask]
    )

    routed = np.full(len(X_eval), 2, dtype=int)
    not_c = np.flatnonzero(c_router.predict(X_eval[["alcohol"]]).astype(int) == 0)
    if len(not_c):
        routed[not_c] = ab_router.predict(X_eval.iloc[not_c][AB_ROUTER_FEATURES]).astype(int)
    return routed


def apply_routed_thresholds(score, routed, a_thresholds, b_threshold):
    score = np.asarray(score)
    routed = np.asarray(routed)
    pred = np.empty(len(score), dtype=int)
    in_a = routed == 0
    in_b = routed == 1
    in_c = routed == 2
    if not np.all(in_a | in_b | in_c):
        raise ValueError(f"Unknown router outputs: {np.unique(routed[~(in_a | in_b | in_c)]).tolist()}")
    pred[in_a] = apply_thresholds(score[in_a], a_thresholds, GROUP_A)
    pred[in_b] = apply_thresholds(score[in_b], [b_threshold], GROUP_B)
    pred[in_c] = GROUP_C[0]
    return pred


def fit_routed_thresholds(y, score, routed, labels):
    """Tune two A cutpoints and one B cutpoint jointly against full-label QWK."""
    y = np.asarray(y)
    score = np.asarray(score)
    routed = np.asarray(routed)
    groups = group_codes(y)
    a_thresholds = fit_thresholds(y[groups == 0], score[groups == 0], GROUP_A)
    b_threshold = fit_thresholds(y[groups == 1], score[groups == 1], GROUP_B)[0]
    initial = np.r_[a_thresholds, b_threshold]
    y_codes = np.searchsorted(labels, y)

    def loss(cuts):
        pred = apply_routed_thresholds(score, routed, np.sort(cuts[:2]), cuts[2])
        pred_codes = np.searchsorted(labels, pred)
        return -qwk_fast(y_codes, pred_codes, len(labels))

    best = initial
    for _ in range(3):
        result = minimize(
            loss,
            best,
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-7},
        )
        if result.fun >= loss(best) - 1e-9:
            break
        best = result.x
    return np.sort(best[:2]), float(best[2])


def route_metrics(y, routed):
    truth = group_codes(y)
    return {
        "router_accuracy": accuracy_score(truth, routed),
        "router_recall_A": float(np.mean(routed[truth == 0] == 0)),
        "router_recall_B": float(np.mean(routed[truth == 1] == 1)),
        "router_recall_C": float(np.mean(routed[truth == 2] == 2)),
    }


def evaluate_seed(X, y, labels, outer, seed):
    methods = ("global_thresholds", "E19_router_thresholds", "E20_router_thresholds")
    predictions = {method: np.empty(len(y), dtype=int) for method in methods}
    router_predictions = {"E19_router_thresholds": np.empty(len(y), dtype=int),
                          "E20_router_thresholds": np.empty(len(y), dtype=int)}
    fold_qwk = {method: [] for method in methods}
    threshold_rows = []

    for outer_i, (outer_train, outer_valid) in enumerate(outer):
        X_outer_train, X_outer_valid = X.iloc[outer_train], X.iloc[outer_valid]
        y_outer_train = y[outer_train]
        inner = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + outer_i)
        inner_score = np.zeros(len(outer_train))
        inner_routed = {
            "E19_router_thresholds": np.zeros(len(outer_train), dtype=int),
            "E20_router_thresholds": np.zeros(len(outer_train), dtype=int),
        }

        for inner_i, (inner_train, inner_valid) in enumerate(inner.split(X_outer_train, y_outer_train)):
            X_inner_train = X_outer_train.iloc[inner_train]
            X_inner_valid = X_outer_train.iloc[inner_valid]
            y_inner_train = y_outer_train[inner_train]
            inner_score[inner_valid] = fit_predict_regressor(
                X_inner_train, y_inner_train, X_inner_valid, seed
            )
            inner_routed["E19_router_thresholds"][inner_valid] = fit_predict_e19_router(
                X_inner_train, y_inner_train, X_inner_valid, seed
            )
            inner_routed["E20_router_thresholds"][inner_valid] = fit_predict_e20_router(
                X_inner_train, y_inner_train, X_inner_valid, seed
            )

        global_thresholds = fit_thresholds(y_outer_train, inner_score, labels)
        routed_thresholds = {
            method: fit_routed_thresholds(y_outer_train, inner_score, routed, labels)
            for method, routed in inner_routed.items()
        }

        outer_score = fit_predict_regressor(X_outer_train, y_outer_train, X_outer_valid, seed)
        predictions["global_thresholds"][outer_valid] = apply_thresholds(
            outer_score, global_thresholds, labels
        )
        threshold_rows.append({
            "seed": seed,
            "outer_fold": outer_i,
            "method": "global_thresholds",
            **{f"threshold_{i + 1}": value for i, value in enumerate(global_thresholds)},
        })

        for method, route_fit in (
            ("E19_router_thresholds", fit_predict_e19_router),
            ("E20_router_thresholds", fit_predict_e20_router),
        ):
            routed = route_fit(X_outer_train, y_outer_train, X_outer_valid, seed)
            router_predictions[method][outer_valid] = routed
            a_thresholds, b_threshold = routed_thresholds[method]
            predictions[method][outer_valid] = apply_routed_thresholds(
                outer_score, routed, a_thresholds, b_threshold
            )
            threshold_rows.append({
                "seed": seed,
                "outer_fold": outer_i,
                "method": method,
                "a_threshold_1": a_thresholds[0],
                "a_threshold_2": a_thresholds[1],
                "b_threshold": b_threshold,
            })

        for method in methods:
            fold_qwk[method].append(qwk(y[outer_valid], predictions[method][outer_valid]))
        print(
            f"seed {seed:2d} outer {outer_i + 1}: "
            + ", ".join(f"{method}={fold_qwk[method][-1]:.4f}" for method in methods),
            flush=True,
        )

    rows = []
    for method in methods:
        pred = predictions[method]
        row = {
            "method": method,
            "seed": seed,
            "qwk": float(np.mean(fold_qwk[method])),
            "qwk_sd_over_folds": float(np.std(fold_qwk[method])),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            **{f"recall_{quality}": float(np.mean(pred[y == quality] == quality))
               for quality in CLASSES},
            **{f"fold{i}": value for i, value in enumerate(fold_qwk[method])},
        }
        if method != "global_thresholds":
            row.update(route_metrics(y, router_predictions[method]))
        rows.append(row)
    return rows, threshold_rows


def run():
    started = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=2026).split(X, y))

    rows, threshold_rows = [], []
    for seed in SEEDS:
        seed_rows, seed_thresholds = evaluate_seed(X, y, labels, outer, seed)
        rows.extend(seed_rows)
        threshold_rows.extend(seed_thresholds)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "hierarchical_thresholds.csv", index=False, float_format="%.6f")
    pd.DataFrame(threshold_rows).to_csv(
        RESULTS / "hierarchical_thresholds_cutpoints.csv", index=False, float_format="%.6f"
    )

    summary = results.groupby("method", sort=False).agg(
        qwk_mean=("qwk", "mean"),
        qwk_sd_across_seeds=("qwk", "std"),
        accuracy_mean=("accuracy", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        **{f"recall_{quality}_mean": (f"recall_{quality}", "mean") for quality in CLASSES},
    ).reset_index()
    baseline = results[results.method == "global_thresholds"].set_index("seed")
    summary_rows = []
    for _, row in summary.iterrows():
        method = row["method"]
        method_results = results[results.method == method].set_index("seed")
        delta = method_results["qwk"] - baseline["qwk"]
        folds_improved = 0
        if method != "global_thresholds":
            for fold_i in range(N_SPLITS):
                folds_improved += int(
                    (method_results[f"fold{fold_i}"] > baseline[f"fold{fold_i}"]).sum()
                )
        summary_rows.append({
            **row.to_dict(),
            "vs_global_qwk_mean": float(delta.mean()),
            "vs_global_qwk_sd_across_seeds": float(delta.std(ddof=1)) if method != "global_thresholds" else np.nan,
            "seeds_improved_vs_global": int((delta > 0).sum()) if method != "global_thresholds" else np.nan,
            "folds_improved_vs_global": folds_improved if method != "global_thresholds" else np.nan,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "hierarchical_thresholds_summary.csv", index=False, float_format="%.6f")
    print("\nNested-CV summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nDone in {time.time() - started:.0f}s")


if __name__ == "__main__":
    run()
