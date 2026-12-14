"""E29: can an MLP be made to use the other ten features together with alcohol?

Four ways to push weight off alcohol, each a change to the E27 `wide` network (2 x 64 ReLU, dropout 0.1, MSE, Nadam,
standardised inputs = the 11 features + the alcohol step indicators >= 10, 11, 12; early stopping on 10%):

    alcohol_dropout      during training, alcohol and its three steps are set to the training mean (0 after
                         standardising) for a random 50% of each batch, so the network must also predict without them
    attribution_penalty  loss = MSE + 0.5 * mean share of |gradient x input| that falls on alcohol and its steps
                         (an "attribution prior"); gradient x input is FACE's contribution for a ReLU network
    residual             two stages: f = small MLP (16 ReLU) on alcohol + steps; g = the 64-64 MLP on the other ten
                         features, fitted to y - f; prediction f + g
    capped_branch        one network with two additive branches trained jointly: alcohol + steps -> 16 ReLU -> 1,
                         clipped to [-0.5, +0.5] quality points (a fixed ReLU clip), plus the 64-64 branch on the
                         other ten features

The strengths (50%, 0.5, cap 0.5) were fixed before any result was seen; they are not tuned.
Base folds common.folds (seed 42), 3 seeds averaged, nested-CV QWK (outer seed 2026), paired with the E27 wide MLP
(oof/mlp_face_wide.npz) and lgbm_reg on the same outer folds. Extra diagnostics on the out-of-fold score:
Spearman with quality, and inside the problem band (alcohol < 10%) the AUC for class 6 vs class 5 (does the network
now separate the class-6 wines that every model predicts as 5?).

Explanations: each variant fitted on all of train (seed 1), gradient x input on 3,000 training wines (contributions
relative to the training mean; the step contributions are added to alcohol's). For a plain ReLU stack this is exactly
FACE; the script checks that against the vendored FACEExplainer on the alcohol_dropout network.

Runs in the E27 environment (TF 2.10 / Python 3.10), from the repo root:
    uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \\
        --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_alcohol_constraints.py
Writes results/mlp_alcohol_constraints_{summary,importance}.csv and oof/constrained/*.npz (a subfolder, so
ensemble.py does not pick these up). QUICK=1 runs one fold, one seed, 3 epochs as a smoke test.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_face import N_EXPLAIN, OOF_DIR, RESULTS, SEEDS, FACEExplainer, nested  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import keras  # noqa: E402
from keras.callbacks import EarlyStopping  # noqa: E402
from keras.layers import Add, Dense, Dropout, Input, Lambda  # noqa: E402
from common import FEATURES, STEP_NAMES, TARGET, alcohol_steps, folds, load_data  # noqa: E402

QUICK = os.environ.get("QUICK") == "1"
COLS = FEATURES + STEP_NAMES
ALC = [FEATURES.index("alcohol")] + [len(FEATURES) + i for i in range(len(STEP_NAMES))]
OTHERS = [i for i, f in enumerate(FEATURES) if f != "alcohol"]
MASK_P, PENALTY, CAP = 0.5, 0.5, 0.5
VARIANTS = ["alcohol_dropout", "attribution_penalty", "residual", "capped_branch"]
OUT = OOF_DIR / "constrained"
MAX_RETRIES = 5
EPOCHS = 3 if QUICK else 300


class Constrained(keras.Model):
    """Functional model with an optional alcohol mask and an optional attribution penalty in the training step."""

    def setup(self, mask_p=0.0, penalty=0.0):
        self.mask_p, self.penalty = mask_p, penalty
        self.alc_cols = tf.constant(np.isin(np.arange(len(COLS)), ALC).astype("float32"))
        return self

    def train_step(self, data):
        x, y = data
        if self.mask_p:
            drop = tf.cast(tf.random.uniform((tf.shape(x)[0], 1)) < self.mask_p, x.dtype)
            x = x * (1.0 - drop * self.alc_cols)
        with tf.GradientTape() as tape:
            if self.penalty:
                with tf.GradientTape() as inner:
                    inner.watch(x)
                    pred = self(x, training=True)
                a = tf.abs(inner.gradient(pred, x) * x)
                share = tf.reduce_sum(a * self.alc_cols, 1) / (tf.reduce_sum(a, 1) + 1e-6)
                pen = self.penalty * tf.reduce_mean(share)
            else:
                pred = self(x, training=True)
                pen = 0.0
            loss = self.compiled_loss(y, pred) + pen
        self.optimizer.apply_gradients(zip(tape.gradient(loss, self.trainable_variables), self.trainable_variables))
        self.compiled_metrics.update_state(y, pred)
        return {m.name: m.result() for m in self.metrics}


def mlp(h, layers=(64, 64), dropout=0.1):
    for units in layers:
        h = Dense(units, activation="relu")(h)
        if dropout:
            h = Dropout(dropout)(h)
    return Dense(1)(h)


def build(variant, seed, n_in=len(COLS)):
    keras.utils.set_random_seed(seed)
    inp = Input(shape=(n_in,))
    if variant == "capped_branch":
        a = mlp(Lambda(lambda t: tf.gather(t, ALC, axis=1))(inp), layers=(16,), dropout=0.0)
        # clip(a, -c, c) = relu(a + c) - relu(a - c) - c, with fixed weights
        clip_in = Dense(2, activation="relu", trainable=False,
                        kernel_initializer=keras.initializers.Constant([[1.0, 1.0]]),
                        bias_initializer=keras.initializers.Constant([CAP, -CAP]))(a)
        a = Dense(1, trainable=False, kernel_initializer=keras.initializers.Constant([[1.0], [-1.0]]),
                  bias_initializer=keras.initializers.Constant([-CAP]))(clip_in)
        out = Add()([a, mlp(Lambda(lambda t: tf.gather(t, OTHERS, axis=1))(inp))])
        model = Constrained(inputs=inp, outputs=out).setup()
    elif variant == "stage1":  # residual design, alcohol part
        model = Constrained(inputs=inp, outputs=mlp(inp, layers=(16,), dropout=0.0)).setup()
    elif variant == "stage2":  # residual design, other-features part
        model = Constrained(inputs=inp, outputs=mlp(inp)).setup()
    else:
        model = Constrained(inputs=inp, outputs=mlp(inp)).setup(
            mask_p=MASK_P if variant == "alcohol_dropout" else 0.0,
            penalty=PENALTY if variant == "attribution_penalty" else 0.0)
    model.compile(optimizer="nadam", loss="mean_squared_error")
    return model


def train(model, x, y):
    stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit(x, y, epochs=EPOCHS, batch_size=128, validation_split=0.1, callbacks=[stop], verbose=0)
    return len(hist.history["loss"]) - (stop.patience if stop.stopped_epoch else 0)


def fit_alive(variant, seed, x, y, check=True):
    for retry in range(MAX_RETRIES + 1):
        model = build(variant, seed + 1000 * retry, x.shape[1])
        epochs = train(model, x, y)
        if not check or QUICK or model.predict(x[-len(x) // 10:], verbose=0).std() >= 0.05:
            return model, epochs, retry
    raise RuntimeError(f"{variant}: every refit collapsed")


def fit_variant(variant, seed, x, y):
    """Returns a predict function on the full 14-column input, epochs, retries and the Keras model (None for the
    two-stage design)."""
    if variant != "residual":
        model, ep, r = fit_alive(variant, seed, x, y)
        return (lambda t, training=False: model(t, training=training)), ep, r, model
    f, ep1, r = fit_alive("stage1", seed, x[:, ALC], y)
    resid = y - f.predict(x[:, ALC], verbose=0).ravel()
    g, ep2, _ = fit_alive("stage2", seed, x[:, OTHERS], resid.astype("float32"), check=False)
    return (lambda t, training=False: f(tf.gather(t, ALC, axis=1), training=training)
            + g(tf.gather(t, OTHERS, axis=1), training=training)), ep1 + ep2, r, None


def predict(net, x):
    return np.concatenate([net(tf.constant(x[i:i + 4096], tf.float32)).numpy().ravel()
                           for i in range(0, len(x), 4096)])


def grad_x_input(net, x):
    """Per-input contributions (gradient x input, relative to the standardised mean 0) and the network output."""
    t = tf.constant(x, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(t)
        out = net(t, training=False)
    return (tape.gradient(out, t) * t).numpy(), out.numpy().ravel()


def design(X):
    return np.column_stack([X[FEATURES].to_numpy(dtype="float32"), alcohol_steps(X)])


def band_auc(score, y, alcohol):
    m = (alcohol < 10) & np.isin(y, [5, 6])
    return roc_auc_score(y[m] == 6, score[m])


def main():
    started = time.time()
    train_df, test_df = load_data()
    X, X_test = design(train_df), design(test_df)
    y = train_df[TARGET].to_numpy()
    alcohol = train_df["alcohol"].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    seeds = SEEDS[:1] if QUICK else SEEDS
    base_folds = list(folds(y))[:1] if QUICK else list(folds(y))
    OUT.mkdir(parents=True, exist_ok=True)

    e27 = np.load(OOF_DIR / "mlp_face_wide.npz")["oof_score"]
    lgbm = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]
    f_e27, f_lgbm = nested(e27, y, labels, outer), nested(lgbm, y, labels, outer)

    def row(name, score, f, **extra):
        return dict(model=name, qwk_mean=f.mean(), qwk_sd_over_folds=f.std(), vs_e27=(f - f_e27).mean(),
                    vs_e27_sd=(f - f_e27).std(), folds_better_than_e27=int((f > f_e27).sum()),
                    vs_lgbm_reg=(f - f_lgbm).mean(), rmse=float(np.sqrt(np.mean((score - y) ** 2))),
                    spearman_with_quality=spearmanr(score, y).statistic,
                    spearman_with_alcohol=spearmanr(score, alcohol).statistic,
                    auc_6_vs_5_alcohol_below_10=band_auc(score, y, alcohol), **extra)

    rows = [row("E27 wide MLP (baseline)", e27, f_e27), row("lgbm_reg (reference)", lgbm, f_lgbm)]
    imp_rows = []
    for variant in VARIANTS:
        t0 = time.time()
        oof = np.zeros((len(seeds), len(y)))
        test_score = np.zeros(len(X_test))
        epochs, retries = [], 0
        for fold, (tr, va) in enumerate(base_folds, start=1):
            scaler = StandardScaler().fit(X[tr])
            x_tr, x_va, x_te = (scaler.transform(d).astype("float32") for d in (X[tr], X[va], X_test))
            for s, seed in enumerate(seeds):
                net, ep, r, _ = fit_variant(variant, seed, x_tr, y[tr].astype("float32"))
                epochs.append(ep)
                retries += r
                oof[s, va] = predict(net, x_va)
                test_score += predict(net, x_te) / (len(seeds) * len(base_folds))
            print(f"{variant}: fold {fold}/{len(base_folds)} done ({time.time() - t0:.0f}s)", flush=True)
        if QUICK:
            print(f"{variant}: quick run ok, oof sd {oof[0, base_folds[0][1]].std():.3f}")
            continue
        bag = oof.mean(0)
        np.savez(OUT / f"{variant}.npz", oof_score=bag, test_score=test_score, oof_seed_scores=oof)
        for i, s in enumerate(seeds):
            rows.append(row(f"{variant}, seed {s}", oof[i], nested(oof[i], y, labels, outer)))
        rows.append(row(f"{variant}, mean of {len(seeds)} seeds", bag, nested(bag, y, labels, outer),
                        dead_fits_refitted=retries, mean_epochs=float(np.mean(epochs)),
                        minutes=(time.time() - t0) / 60))

        # attributions of a network fitted on all of train
        scaler = StandardScaler().fit(X)
        xs = scaler.transform(X).astype("float32")
        net, _, _, model = fit_variant(variant, SEEDS[0], xs, y.astype("float32"))
        ex = np.random.default_rng(0).choice(len(y), N_EXPLAIN, replace=False)
        contrib, out = grad_x_input(net, xs[ex])
        feat = contrib[:, :len(FEATURES)].copy()
        feat[:, FEATURES.index("alcohol")] += contrib[:, len(FEATURES):].sum(1)
        mean_abs = np.abs(feat).mean(0)
        for j, f in enumerate(FEATURES):
            imp_rows.append(dict(variant=variant, feature=f, mean_abs=mean_abs[j],
                                 share_pct=100 * mean_abs[j] / mean_abs.sum()))
        intercept = out - contrib.sum(1)
        print(f"{variant}: alcohol share {100 * mean_abs[FEATURES.index('alcohol')] / mean_abs.sum():.1f}%, "
              f"intercept range {intercept.min():.3f}..{intercept.max():.3f}", flush=True)
        if variant == "alcohol_dropout":  # gradient x input == FACE for a plain ReLU stack
            face = FACEExplainer(keras.Model(model.inputs, model.outputs))
            check = np.array([face.explain(xs[i])[0][1:] for i in ex[:200]])
            print(f"gradient x input vs FACE, 200 wines: max |diff| = {np.abs(check - contrib[:200]).max():.2e}")

    if QUICK:
        print(f"quick run done in {time.time() - started:.0f}s")
        return
    e27_imp = pd.read_csv(RESULTS / "mlp_face_importance.csv")
    for _, r in e27_imp.iterrows():
        imp_rows.append(dict(variant="E27 wide MLP (baseline)", feature=r["feature"], mean_abs=r["face_mean_abs"],
                             share_pct=r["face_share_pct"]))
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(RESULTS / "mlp_alcohol_constraints_importance.csv", index=False, float_format="%.6f")
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "mlp_alcohol_constraints_summary.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 250)
    print("\nNested-CV QWK (same outer folds as ensemble.py):")
    print(summary.drop(columns=["vs_lgbm_reg"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nShare of mean |attribution| (%), alcohol incl. steps:")
    print(imp.pivot(index="feature", columns="variant", values="share_pct").round(1)
          .sort_values("E27 wide MLP (baseline)", ascending=False).to_string())
    print("\nMean |attribution| summed over the ten other features (quality points):")
    print(imp[imp["feature"] != "alcohol"].groupby("variant")["mean_abs"].sum().round(3).to_string())
    print(f"Done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
