"""E30: alcohol baseline + lambda x chemistry correction, with lambda chosen by nested CV.

    y_hat = f(alcohol) + lambda * g(other ten features)

f: MLP on alcohol + the three step indicators (16 ReLU), trained on quality. g: the 64-64 ReLU MLP (dropout 0.1) on
the other ten features, trained on the residual y - f(alcohol) of its training rows. Both as in the E29 `residual`
variant, which is this model with lambda = 1. f and g out-of-fold scores are kept apart (base folds common.folds,
seed 42; 3 seeds averaged), so every lambda is scored on the same networks.

Lambda grid 0, 0.1, ..., 1.5. Nested: in each outer fold (StratifiedKFold seed 2026) lambda and the QWK cut points
are chosen on the other 4/5 of the OOF rows (best QWK there, cut points fitted per lambda), then scored on the held-out
1/5. Also reported: the QWK curve at every fixed lambda (cut points nested as usual), paired with lgbm_reg.

Explanations: lambda = the value chosen on all OOF rows; f and g refitted on all of train (seed 1). Each wine's
prediction splits exactly into baseline f + correction lambda*g; the script reports how large the correction is and
how many predicted classes it changes, plus four example wines.

Runs in the E27 environment (TF 2.10 / Python 3.10), from the repo root:
    uv run --no-project --python 3.10 --with "tensorflow==2.10.*" --with "numpy<1.24" --with "pandas<2.1" \\
        --with "scikit-learn<1.4" --with "scipy<1.12" --with "matplotlib<3.9" python src/mlp_residual_lambda.py
Writes results/mlp_residual_lambda_{curve,folds,summary,examples}.csv, figures/mlp_face/residual_lambda.png and
oof/constrained/residual_parts.npz.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_alcohol_constraints import ALC, OTHERS, OUT, band_auc, design, fit_alive, predict  # noqa: E402
from mlp_face import FIGURES, OOF_DIR, RESULTS, SEEDS, nested  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from common import FEATURES, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402

LAMBDAS = np.round(np.arange(0, 1.51, 0.1), 2)


def fit_parts(seed, x, y):
    f, _, _ = fit_alive("stage1", seed, x[:, ALC], y)
    resid = (y - f.predict(x[:, ALC], verbose=0).ravel()).astype("float32")
    g, _, _ = fit_alive("stage2", seed, x[:, OTHERS], resid, check=False)
    return f, g


def fit_qwk(y, score, labels):
    thr = fit_thresholds(y, score, labels)
    return qwk(y, apply_thresholds(score, thr, labels)), thr


def main():
    started = time.time()
    train_df, test_df = load_data()
    X, X_test = design(train_df), design(test_df)
    y = train_df[TARGET].to_numpy()
    alcohol = train_df["alcohol"].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    # ---------------------------------------------------------------- out-of-fold f and g, 3 seeds
    F = np.zeros((len(SEEDS), len(y)))
    G = np.zeros((len(SEEDS), len(y)))
    F_test, G_test = np.zeros(len(X_test)), np.zeros(len(X_test))
    for fold, (tr, va) in enumerate(folds(y), start=1):
        scaler = StandardScaler().fit(X[tr])
        x_tr, x_va, x_te = (scaler.transform(d).astype("float32") for d in (X[tr], X[va], X_test))
        for s, seed in enumerate(SEEDS):
            f, g = fit_parts(seed, x_tr, y[tr].astype("float32"))
            F[s, va] = predict(f, x_va[:, ALC])
            G[s, va] = predict(g, x_va[:, OTHERS])
            F_test += predict(f, x_te[:, ALC]) / (len(SEEDS) * 5)
            G_test += predict(g, x_te[:, OTHERS]) / (len(SEEDS) * 5)
        print(f"fold {fold}/5 done ({time.time() - started:.0f}s)", flush=True)
    f_oof, g_oof = F.mean(0), G.mean(0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "residual_parts.npz", f_oof=f_oof, g_oof=g_oof, f_test=F_test, g_test=G_test,
             f_seed=F, g_seed=G)

    lgbm = np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"]
    f_lgbm = nested(lgbm, y, labels, outer)

    # ---------------------------------------------------------------- QWK at every fixed lambda
    curve = []
    for lam in LAMBDAS:
        score = f_oof + lam * g_oof
        q = nested(score, y, labels, outer)
        curve.append(dict(lam=lam, qwk_mean=q.mean(), qwk_sd_over_folds=q.std(), vs_lgbm_reg=(q - f_lgbm).mean(),
                          vs_lgbm_reg_sd=(q - f_lgbm).std(), folds_better_than_lgbm=int((q > f_lgbm).sum()),
                          rmse=float(np.sqrt(np.mean((score - y) ** 2))),
                          auc_6_vs_5_alcohol_below_10=band_auc(score, y, alcohol)))
    curve = pd.DataFrame(curve)

    # ---------------------------------------------------------------- nested lambda choice
    fold_rows = []
    for k, (tr, va) in enumerate(outer, start=1):
        inner = [(lam, *fit_qwk(y[tr], f_oof[tr] + lam * g_oof[tr], labels)) for lam in LAMBDAS]
        lam, q_in, thr = max(inner, key=lambda t: t[1])
        q_out = qwk(y[va], apply_thresholds(f_oof[va] + lam * g_oof[va], thr, labels))
        fold_rows.append(dict(outer_fold=k, chosen_lambda=lam, qwk_inner=q_in, qwk_held_out=q_out,
                              lgbm_reg_held_out=f_lgbm[k - 1]))
    fold_df = pd.DataFrame(fold_rows)
    q = fold_df["qwk_held_out"].to_numpy()
    lam_all = LAMBDAS[int(np.argmax([fit_qwk(y, f_oof + lam * g_oof, labels)[0] for lam in LAMBDAS]))]
    summary = pd.DataFrame([
        dict(model="f + lambda*g, lambda chosen in each outer fold", qwk_mean=q.mean(), qwk_sd_over_folds=q.std(),
             vs_lgbm_reg=(q - f_lgbm).mean(), vs_lgbm_reg_sd=(q - f_lgbm).std(),
             folds_better_than_lgbm=int((q > f_lgbm).sum()),
             lambdas=" ".join(f"{v:g}" for v in fold_df["chosen_lambda"])),
        dict(model="alcohol branch only (lambda = 0)", **curve.iloc[0][["qwk_mean", "qwk_sd_over_folds",
                                                                         "vs_lgbm_reg", "vs_lgbm_reg_sd"]]),
        dict(model="full correction (lambda = 1, E29 residual)", **curve[curve["lam"] == 1].iloc[0][
            ["qwk_mean", "qwk_sd_over_folds", "vs_lgbm_reg", "vs_lgbm_reg_sd"]]),
        dict(model="lgbm_reg (reference)", qwk_mean=f_lgbm.mean(), qwk_sd_over_folds=f_lgbm.std(), vs_lgbm_reg=0.0),
        dict(model="lambda chosen on all OOF rows (used for the explanations)", lambdas=f"{lam_all:g}"),
    ])

    # ---------------------------------------------------------------- explanations, fitted on all of train
    scaler = StandardScaler().fit(X)
    xs = scaler.transform(X).astype("float32")
    f, g = fit_parts(SEEDS[0], xs, y.astype("float32"))
    base, corr = predict(f, xs[:, ALC]), lam_all * predict(g, xs[:, OTHERS])
    thr = fit_thresholds(y, f_oof + lam_all * g_oof, labels)
    pred_base, pred_full = apply_thresholds(base, thr, labels), apply_thresholds(base + corr, thr, labels)
    changed = pred_base != pred_full
    stats = dict(lam=lam_all, sd_baseline=base.std(), sd_correction=corr.std(),
                 mean_abs_correction=np.abs(corr).mean(), p95_abs_correction=np.quantile(np.abs(corr), 0.95),
                 share_class_changed=changed.mean(),
                 changed_and_now_right=(changed & (pred_full == y)).sum(),
                 changed_and_now_wrong=(changed & (pred_base == y)).sum())
    summary = pd.concat([summary, pd.DataFrame([dict(model="explanation statistics (all of train)", **stats)])])

    ex = []
    low6 = np.flatnonzero((alcohol < 10) & (y == 6))
    picks = {"typical wine predicted 5": np.flatnonzero(pred_full == 5),
             "typical wine predicted 6": np.flatnonzero(pred_full == 6),
             "typical wine predicted 7": np.flatnonzero(pred_full == 7),
             "class-6 wine under 10% alcohol with the largest positive correction": low6}
    for label, idx in picks.items():
        if label.startswith("typical"):
            i = idx[np.argmin(np.abs((base + corr)[idx] - np.median((base + corr)[idx])))]
        else:
            i = idx[np.argmax(corr[idx])]
        ex.append(dict(example=label, true_class=int(y[i]), alcohol=alcohol[i], baseline_from_alcohol=base[i],
                       chemistry_correction=corr[i], score=base[i] + corr[i], class_from_baseline=int(pred_base[i]),
                       predicted_class=int(pred_full[i]), **{c: train_df.iloc[i][c] for c in FEATURES if c != "alcohol"}))
    ex = pd.DataFrame(ex)

    RESULTS.mkdir(exist_ok=True)
    curve.to_csv(RESULTS / "mlp_residual_lambda_curve.csv", index=False, float_format="%.6f")
    fold_df.to_csv(RESULTS / "mlp_residual_lambda_folds.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS / "mlp_residual_lambda_summary.csv", index=False, float_format="%.6f")
    ex.to_csv(RESULTS / "mlp_residual_lambda_examples.csv", index=False, float_format="%.5f")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.errorbar(curve["lam"], curve["qwk_mean"], yerr=curve["qwk_sd_over_folds"] / np.sqrt(5), marker="o",
                color="#257de0", capsize=3)
    ax.axhline(f_lgbm.mean(), color="#f47230", ls="--", lw=1)
    ax.text(LAMBDAS[-1], f_lgbm.mean(), "lgbm_reg", color="#f47230", ha="right", va="bottom")
    ax.set_xlabel("λ (weight on the chemistry correction)")
    ax.set_ylabel("Nested-CV QWK (± SE over folds)")
    ax.set_title("QWK of f(alcohol) + λ·g(other ten)")
    ax = axes[1]
    ax.scatter(alcohol, corr, s=3, alpha=0.25, color="#257de0", linewidths=0)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xlabel("Alcohol (%)")
    ax.set_ylabel(f"Chemistry correction λ·g (λ = {lam_all:g})")
    ax.set_title("How far the other ten features move each wine")
    fig.tight_layout()
    fig.savefig(FIGURES / "residual_lambda.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print("\nQWK at each fixed lambda (nested cut points):")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nNested lambda choice per outer fold:")
    print(fold_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nSummary:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nExamples:")
    print(ex.iloc[:, :8].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Done in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
