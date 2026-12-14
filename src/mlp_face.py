"""E27: a Keras MLP regressor explained with FACE (Feature Attribution Computed Exactly).

FACE (Carles-Bou & Carmona, Neural Networks 2026; https://github.com/CarlesBou/mlpxai, vendored in src/vendor/mlpxai)
is a local post-hoc explainer for ReLU feed-forward networks. A ReLU network is exactly linear around any input, so
each prediction splits into an intercept plus one contribution per feature that sum to the network's output exactly.

Two FACE-compatible networks (ReLU, linear output, MSE, Nadam, standardised inputs, early stopping on 10%):
    repo   the repository's regression architecture, 11 -> 30 -> 20 -> 5 -> 1
    wide   2 x 64 with dropout 0.1, plus the alcohol step indicators (>= 10, 11, 12) as inputs, like the E18 MLP
A ReLU network can "die" and output a constant (the 5-unit layer of `repo` is prone to it); a fit whose validation
predictions have SD < 0.05 is discarded and refitted with another seed, and the retries are counted. Base folds =
common.folds (seed 42), 3 seeds per fold, averaged. Scored like every other model: cut points fitted on 4/5 of the out-of-fold scores, applied to the
other 1/5 (outer StratifiedKFold seed 2026), paired with lgbm_reg on the same outer folds.

Explanations: the better variant, trained on all of train (seed 1). FACE on 3,000 training wines: fidelity check (sum of
contributions vs network output), global importance (mean |contribution|) next to TreeSHAP for lgbm_reg, alcohol's
contribution against alcohol, and local explanations for one typical wine per predicted class. Contributions are in
quality units relative to an average wine (inputs are standardised, so 0 = the training mean). For `wide`, the three
step indicators' contributions are added to alcohol's ("alcohol (incl. steps)").

The vendored FACE code needs Keras 2 (TensorFlow 2.10, Python 3.10), not the project .venv. Run from the repo root:
    uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \
        --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_face.py
Writes oof/mlp_face.npz (repo), oof/mlp_face_wide.npz, results/mlp_face_*.csv, figures/mlp_face/*.png (~5 min).
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))
import keras  # noqa: E402
from keras.callbacks import EarlyStopping  # noqa: E402
from keras.layers import Dense, Dropout, Input  # noqa: E402
from keras.models import Model  # noqa: E402

from common import (  # noqa: E402
    FEATURES, ROOT, STEP_NAMES, TARGET, alcohol_steps, apply_thresholds, fit_thresholds, folds, load_data, qwk,
)
from mlpxai.explainers.face.kerasface import FACEExplainer  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "mlp_face"
OOF_DIR = ROOT / "oof"
SEEDS = [1, 2, 3]
N_EXPLAIN = 3000
VARIANTS = {"repo": dict(layers=(30, 20, 5), dropout=0.0, steps=False),
            "wide": dict(layers=(64, 64), dropout=0.1, steps=True)}
OOF_NAMES = {"repo": "mlp_face", "wide": "mlp_face_wide"}
MAX_RETRIES = 5


def inputs(X, variant):
    if not VARIANTS[variant]["steps"]:
        return X
    return X.assign(**dict(zip(STEP_NAMES, alcohol_steps(X).T)))


def build(variant, seed):
    cfg = VARIANTS[variant]
    keras.utils.set_random_seed(seed)
    inp = Input(shape=(len(FEATURES) + 3 * cfg["steps"],))
    h = inp
    for units in cfg["layers"]:
        h = Dense(units, activation="relu")(h)
        if cfg["dropout"]:
            h = Dropout(cfg["dropout"])(h)
    out = Dense(1, activation="linear")(h)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer="nadam", loss="mean_squared_error")
    return model


def fit_alive(variant, seed, X, y):
    """Fit; refit with a new seed while the network is dead (near-constant predictions). Returns model, epochs, retries."""
    for retry in range(MAX_RETRIES + 1):
        model = build(variant, seed + 1000 * retry)
        epochs = fit(model, X, y)
        if model.predict(X[-len(X) // 10:], verbose=0).std() >= 0.05:
            return model, epochs, retry
    raise RuntimeError(f"{variant}: every refit collapsed")


def fit(model, X, y):
    stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit(X, y, epochs=300, batch_size=128, validation_split=0.1, callbacks=[stop], verbose=0)
    return len(hist.history["loss"]) - stop.patience if stop.stopped_epoch else len(hist.history["loss"])


def nested(score, y, labels, outer):
    """QWK per outer fold, cut points fitted on the other 4/5 (the protocol of ensemble.py's single models)."""
    return np.array([qwk(y[va], apply_thresholds(score[va], fit_thresholds(y[tr], score[tr], labels), labels))
                     for tr, va in outer])


def cross_validate(variant, X, y, X_test):
    X, X_test = inputs(X, variant), inputs(X_test, variant)
    oof = np.zeros((len(SEEDS), len(y)))
    test = np.zeros(len(X_test))
    epochs, retries = [], 0
    for fold, (tr, va) in enumerate(folds(y), start=1):
        scaler = StandardScaler().fit(X.iloc[tr])
        x_tr, x_va, x_te = (scaler.transform(d) for d in (X.iloc[tr], X.iloc[va], X_test))
        for s, seed in enumerate(SEEDS):
            model, ep, r = fit_alive(variant, seed, x_tr, y[tr].astype("float32"))
            epochs.append(ep)
            retries += r
            oof[s, va] = model.predict(x_va, verbose=0).ravel()
            test += model.predict(x_te, verbose=0).ravel() / (len(SEEDS) * 5)
        print(f"{variant}: fold {fold}/5 done", flush=True)
    return oof, test, epochs, retries


def explain(variant, X, y):
    """FACE on a network fitted to all of train. Step-indicator contributions are folded into alcohol's."""
    Xin = inputs(X, variant)
    scaler = StandardScaler().fit(Xin)
    xs = scaler.transform(Xin)
    model, _, _ = fit_alive(variant, SEEDS[0], xs, y.astype("float32"))
    face = FACEExplainer(model)
    rows = np.random.default_rng(0).choice(len(X), N_EXPLAIN, replace=False)
    contrib = np.array([face.explain(xs[i])[0] for i in rows])  # [intercept, one per input]
    net = model.predict(xs[rows], verbose=0).ravel()
    if contrib.shape[1] > len(FEATURES) + 1:  # fold the 3 step columns into alcohol
        alc = 1 + FEATURES.index("alcohol")
        contrib[:, alc] += contrib[:, len(FEATURES) + 1:].sum(1)
        contrib = contrib[:, :len(FEATURES) + 1]
    return rows, contrib, net


def main():
    started = time.time()
    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    lgbm = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]
    f_lgbm = nested(lgbm, y, labels, outer)
    rows, bags = [], {}
    for variant in VARIANTS:
        oof, test_score, epochs, retries = cross_validate(variant, X, y, X_test)
        bag = bags[variant] = oof.mean(0)
        OOF_DIR.mkdir(exist_ok=True)
        np.savez(OOF_DIR / f"{OOF_NAMES[variant]}.npz", oof_score=bag, test_score=test_score, oof_seed_scores=oof)
        for name, score, ep in [(f"seed {s}", oof[i], epochs[i::len(SEEDS)]) for i, s in enumerate(SEEDS)] + [
                (f"mean of {len(SEEDS)} seeds", bag, epochs)]:
            f = nested(score, y, labels, outer)
            rows.append(dict(variant=variant, model=name, qwk_mean=f.mean(), qwk_sd_over_folds=f.std(),
                             vs_lgbm_reg=(f - f_lgbm).mean(), vs_lgbm_reg_sd=(f - f_lgbm).std(),
                             folds_better_than_lgbm=int((f > f_lgbm).sum()),
                             rmse=float(np.sqrt(np.mean((score - y) ** 2))), mean_epochs=float(np.mean(ep)),
                             collapsed_fits_refitted=retries if name.startswith("mean") else np.nan))
    rows.append(dict(variant="reference", model="lgbm_reg", qwk_mean=f_lgbm.mean(), qwk_sd_over_folds=f_lgbm.std(),
                     vs_lgbm_reg=0.0, rmse=float(np.sqrt(np.mean((lgbm - y) ** 2)))))
    summary = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "mlp_face_summary.csv", index=False, float_format="%.6f")
    bagged = summary[summary["model"].str.startswith("mean")].set_index("variant")["qwk_mean"]
    best = bagged.idxmax()
    bag = bags[best]

    # Class mix of the best variant's bagged OOF predictions (nested cut points).
    pred = np.zeros(len(y), dtype=int)
    for tr, va in outer:
        pred[va] = apply_thresholds(bag[va], fit_thresholds(y[tr], bag[tr], labels), labels)
    cm = pd.crosstab(pd.Series(y, name="actual_quality"), pd.Series(pred, name="predicted_quality")).reindex(
        index=labels, columns=labels, fill_value=0)
    cm.to_csv(RESULTS / "mlp_face_confusion_counts.csv")

    # ------------------------------------------------------------------ FACE explanations (best variant)
    rows_ex, contrib, net = explain(best, X, y)
    intercept, feat = contrib[:, 0], contrib[:, 1:]
    fidelity = np.abs(contrib.sum(1) - net)
    shap = pd.read_csv(RESULTS / "shap_importance_lgbm.csv", index_col=0)
    imp = pd.DataFrame({"feature": FEATURES, "face_mean_abs": np.abs(feat).mean(0), "face_mean": feat.mean(0)})
    imp["face_share_pct"] = 100 * imp["face_mean_abs"] / imp["face_mean_abs"].sum()
    imp["shap_share_pct_lgbm_reg"] = imp["feature"].map(shap["share_pct"])
    imp = imp.sort_values("face_mean_abs", ascending=False)
    imp.insert(0, "variant", best)
    imp["face_rank"] = np.arange(1, len(imp) + 1)
    imp["shap_rank"] = imp["shap_share_pct_lgbm_reg"].rank(ascending=False).astype(int)
    imp.to_csv(RESULTS / "mlp_face_importance.csv", index=False, float_format="%.6f")

    alc_i = FEATURES.index("alcohol")
    dep = pd.DataFrame({"alcohol": X.iloc[rows_ex]["alcohol"].to_numpy(), "face_alcohol": feat[:, alc_i],
                        "intercept": intercept, "net_output": net, "quality": y[rows_ex]})
    dep.to_csv(RESULTS / "mlp_face_alcohol.csv", index=False, float_format="%.5f")

    full_thr = fit_thresholds(y, bag, labels)
    pred_ex = apply_thresholds(net, full_thr, labels)
    local = []
    for c in (5, 6, 7):
        idx = np.flatnonzero(pred_ex == c)
        i = idx[np.argmin(np.abs(net[idx] - np.median(net[idx])))]  # the most typical wine predicted c
        local.append(dict(predicted_class=c, true_class=int(y[rows_ex[i]]), net_output=net[i], intercept=intercept[i],
                          **{f: X.iloc[rows_ex[i]][f] for f in FEATURES},
                          **{f"face: {f}": feat[i, j] for j, f in enumerate(FEATURES)}))
    local = pd.DataFrame(local)
    local.to_csv(RESULTS / "mlp_face_local.csv", index=False, float_format="%.5f")

    # ------------------------------------------------------------------ figures
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = imp.iloc[::-1]
    ypos = np.arange(len(order))
    ax.barh(ypos + 0.2, order["face_share_pct"], height=0.4, label=f"FACE, Keras MLP ({best})", color="#257de0")
    ax.barh(ypos - 0.2, order["shap_share_pct_lgbm_reg"], height=0.4, label="TreeSHAP, lgbm_reg", color="#f47230")
    ax.set_yticks(ypos, order["feature"])
    ax.set_xlabel("Share of total mean |attribution| (%)")
    ax.set_title("Global importance: FACE on the MLP vs TreeSHAP on LightGBM")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(dep["alcohol"], dep["face_alcohol"], s=6, alpha=0.35, color="#257de0", linewidths=0)
    for cut in (10, 11, 12):
        ax.axvline(cut, color="#999999", ls="--", lw=1)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xlabel("Alcohol (%)")
    ax.set_ylabel("FACE contribution of alcohol\n(quality points vs an average wine)")
    ax.set_title("Alcohol's exact contribution to each prediction (3,000 wines)")
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_contribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(local), figsize=(15, 4.8), sharex=True)
    for ax, (_, r) in zip(axes, local.iterrows()):
        vals = np.array([r[f"face: {f}"] for f in FEATURES])
        o = np.argsort(np.abs(vals))
        ax.barh(np.arange(len(FEATURES)), vals[o], color=np.where(vals[o] >= 0, "#257de0", "#ec4647"))
        ax.set_yticks(np.arange(len(FEATURES)), [f"{FEATURES[j]} = {r[FEATURES[j]]:.3g}" for j in o], fontsize=8)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_title(f"Predicted {r['predicted_class']} (true {r['true_class']})\nnet {r['net_output']:.2f} = "
                     f"intercept {r['intercept']:.2f} + {vals.sum():+.2f}", fontsize=10)
        ax.set_xlabel("FACE contribution (quality points)")
    fig.tight_layout()
    fig.savefig(FIGURES / "local_examples.png", dpi=150)
    plt.close(fig)

    print("\nNested-CV QWK (same outer folds as ensemble.py):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nExplained variant: {best}")
    print(f"FACE fidelity on {N_EXPLAIN} wines: max |sum of contributions - network output| = {fidelity.max():.2e}")
    print("\nGlobal importance (FACE vs TreeSHAP shares, %):")
    print(imp[["feature", "face_share_pct", "shap_share_pct_lgbm_reg", "face_rank", "shap_rank"]].round(2)
          .to_string(index=False))
    print("\nPredicted class counts (bagged OOF):", pd.Series(pred).value_counts().sort_index().to_dict())
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
