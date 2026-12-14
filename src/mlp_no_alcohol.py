"""E28: the E27 MLP trained without alcohol, explained with FACE.

Same network and protocol as E27's `wide` variant (2 x 64 ReLU, dropout 0.1, MSE, Nadam, standardised inputs, early
stopping on 10%; dead fits refitted), but on the 10 features without alcohol and without the alcohol step inputs.
Base folds common.folds (seed 42), 3 seeds averaged, nested-CV QWK (outer seed 2026). References on the same outer
folds: lgbm_reg on all 11 features, LightGBM without alcohol (results/score_variants.csv, E13), the E27 wide MLP.

FACE (vendored, src/vendor/mlpxai) on a network fitted to all of train, 3,000 wines: which of the 10 features the
network uses. A proxy check: how strongly the network's score tracks alcohol, which it never sees.

Runs in the E27 environment (TF 2.10 / Python 3.10), from the repo root:
    uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \\
        --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_no_alcohol.py
Writes oof/mlp_no_alcohol.npz, results/mlp_no_alcohol_*.csv and figures/mlp_face/no_alcohol_importance.png.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_face import (  # noqa: E402  (imports keras and the vendored FACE explainer)
    FIGURES, N_EXPLAIN, OOF_DIR, RESULTS, SEEDS, FACEExplainer, fit, nested,
)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from keras.layers import Dense, Dropout, Input  # noqa: E402
from keras.models import Model  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import keras  # noqa: E402
from common import FEATURES, TARGET, apply_thresholds, fit_thresholds, folds, load_data  # noqa: E402

INPUTS = [f for f in FEATURES if f != "alcohol"]
MAX_RETRIES = 5


def build(seed):
    keras.utils.set_random_seed(seed)
    inp = Input(shape=(len(INPUTS),))
    h = inp
    for units in (64, 64):
        h = Dropout(0.1)(Dense(units, activation="relu")(h))
    model = Model(inputs=inp, outputs=Dense(1, activation="linear")(h))
    model.compile(optimizer="nadam", loss="mean_squared_error")
    return model


def fit_alive(seed, X, y):
    for retry in range(MAX_RETRIES + 1):
        model = build(seed + 1000 * retry)
        epochs = fit(model, X, y)
        if model.predict(X[-len(X) // 10:], verbose=0).std() >= 0.05:
            return model, epochs, retry
    raise RuntimeError("every refit collapsed")


def main():
    started = time.time()
    train, test = load_data()
    X, y, X_test = train[INPUTS], train[TARGET].to_numpy(), test[INPUTS]
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    oof = np.zeros((len(SEEDS), len(y)))
    test_score = np.zeros(len(X_test))
    epochs, retries = [], 0
    for fold, (tr, va) in enumerate(folds(y), start=1):
        scaler = StandardScaler().fit(X.iloc[tr])
        x_tr, x_va, x_te = (scaler.transform(d) for d in (X.iloc[tr], X.iloc[va], X_test))
        for s, seed in enumerate(SEEDS):
            model, ep, r = fit_alive(seed, x_tr, y[tr].astype("float32"))
            epochs.append(ep)
            retries += r
            oof[s, va] = model.predict(x_va, verbose=0).ravel()
            test_score += model.predict(x_te, verbose=0).ravel() / (len(SEEDS) * 5)
        print(f"fold {fold}/5 done", flush=True)
    bag = oof.mean(0)
    np.savez(OOF_DIR / "mlp_no_alcohol.npz", oof_score=bag, test_score=test_score, oof_seed_scores=oof)

    lgbm = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]
    f_lgbm = nested(lgbm, y, labels, outer)
    rows = []
    for name, score in [(f"seed {s}", oof[i]) for i, s in enumerate(SEEDS)] + [(f"mean of {len(SEEDS)} seeds", bag)]:
        f = nested(score, y, labels, outer)
        rows.append(dict(model=f"MLP without alcohol, {name}", qwk_mean=f.mean(), qwk_sd_over_folds=f.std(),
                         vs_lgbm_reg=(f - f_lgbm).mean(), rmse=float(np.sqrt(np.mean((score - y) ** 2))),
                         spearman_with_alcohol=spearmanr(score, train["alcohol"]).statistic,
                         spearman_with_quality=spearmanr(score, y).statistic))
    rows[-1]["dead_fits_refitted"] = retries
    rows[-1]["mean_epochs"] = float(np.mean(epochs))
    variants = pd.read_csv(RESULTS / "score_variants.csv").set_index("variant")
    rows.append(dict(model="LightGBM without alcohol (E13)",
                     qwk_mean=variants.loc["the 10 features without alcohol", "qwk"],
                     qwk_sd_over_folds=variants.loc["the 10 features without alcohol", "qwk_sd"]))
    e27 = pd.read_csv(RESULTS / "mlp_face_summary.csv")
    e27_wide = e27[(e27["variant"] == "wide") & e27["model"].str.startswith("mean")].iloc[0]
    rows.append(dict(model="MLP with alcohol (E27 wide)", qwk_mean=e27_wide["qwk_mean"],
                     qwk_sd_over_folds=e27_wide["qwk_sd_over_folds"], vs_lgbm_reg=e27_wide["vs_lgbm_reg"]))
    rows.append(dict(model="lgbm_reg, all 11 features", qwk_mean=f_lgbm.mean(), qwk_sd_over_folds=f_lgbm.std(),
                     vs_lgbm_reg=0.0, spearman_with_alcohol=spearmanr(lgbm, train["alcohol"]).statistic,
                     spearman_with_quality=spearmanr(lgbm, y).statistic))
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "mlp_no_alcohol_summary.csv", index=False, float_format="%.6f")

    pred = np.zeros(len(y), dtype=int)
    for tr, va in outer:
        pred[va] = apply_thresholds(bag[va], fit_thresholds(y[tr], bag[tr], labels), labels)
    pd.crosstab(pd.Series(y, name="actual_quality"), pd.Series(pred, name="predicted_quality")).reindex(
        index=labels, columns=labels, fill_value=0).to_csv(RESULTS / "mlp_no_alcohol_confusion_counts.csv")

    # FACE on a network fitted to all of train
    scaler = StandardScaler().fit(X)
    xs = scaler.transform(X)
    model, _, _ = fit_alive(SEEDS[0], xs, y.astype("float32"))
    face = FACEExplainer(model)
    rows_ex = np.random.default_rng(0).choice(len(X), N_EXPLAIN, replace=False)
    contrib = np.array([face.explain(xs[i])[0] for i in rows_ex])
    net = model.predict(xs[rows_ex], verbose=0).ravel()
    feat = contrib[:, 1:]
    imp = pd.DataFrame({"feature": INPUTS, "face_mean_abs": np.abs(feat).mean(0), "face_mean": feat.mean(0),
                        "spearman_with_alcohol": [spearmanr(X[f], train["alcohol"]).statistic for f in INPUTS],
                        "spearman_with_quality": [spearmanr(X[f], y).statistic for f in INPUTS]})
    imp["face_share_pct"] = 100 * imp["face_mean_abs"] / imp["face_mean_abs"].sum()
    with_alc = pd.read_csv(RESULTS / "mlp_face_importance.csv").set_index("feature")["face_mean_abs"]
    imp["face_mean_abs_with_alcohol_e27"] = imp["feature"].map(with_alc)
    imp = imp.sort_values("face_mean_abs", ascending=False)
    imp.to_csv(RESULTS / "mlp_no_alcohol_importance.csv", index=False, float_format="%.6f")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    order = imp.iloc[::-1]
    ypos = np.arange(len(order))
    ax.barh(ypos + 0.2, order["face_mean_abs"], height=0.4, color="#257de0", label="MLP without alcohol (E28)")
    ax.barh(ypos - 0.2, order["face_mean_abs_with_alcohol_e27"], height=0.4, color="#9c9c9c",
            label="MLP with alcohol (E27)")
    ax.set_yticks(ypos, order["feature"])
    ax.set_xlabel("Mean |FACE contribution| (quality points)")
    ax.set_title("What the network uses once alcohol is removed")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "no_alcohol_importance.png", dpi=150)
    plt.close(fig)

    print("\nNested-CV QWK (same outer folds as ensemble.py):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nFACE fidelity: max |sum - output| = {np.abs(contrib.sum(1) - net).max():.2e}")
    print("\nFACE importance without alcohol:")
    print(imp.drop(columns=["face_mean"]).round(4).to_string(index=False))
    print("\nPredicted class counts:", pd.Series(pred).value_counts().sort_index().to_dict())
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
