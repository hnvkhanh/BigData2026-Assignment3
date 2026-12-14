"""E32: residual LightGBM. Alcohol baseline + lambda x LightGBM correction fitted on the residual.

    y_hat = f(alcohol) + lambda * g(x)

f: LightGBM regression on alcohol alone (LGBM_BASE, 800 trees), trained on quality.
g: LightGBM regression on the residual y - f(alcohol) of its training rows (in-sample f, as in E29/E30), two variants:
    noalc   g sees the other ten features only  -> the model is strictly additive: f(alcohol) + g(chemistry)
    all     g sees all 11 features              -> g may also use alcohol, so alcohol x chemistry interactions
f and g share the base folds of every other model (common.folds, seed 42), and their out-of-fold scores are kept
apart, so every lambda is scored on the same trees.

Lambda grid 0, 0.1, ..., 1.5. Nested exactly as E30: in each outer fold (StratifiedKFold seed 2026) lambda and the QWK
cut points are chosen on the other 4/5 of the OOF rows, then scored on the held-out 1/5; paired with lgbm_reg.

Explanations: f and g refitted on all of train. Alcohol's contribution = f(alcohol) - mean f (exact, one feature) plus,
for the `all` variant, g's TreeSHAP value for alcohol; the other features get lambda x g's path-dependent TreeSHAP
values. The parts add up exactly to the score.

Usage:  .venv/Scripts/python src/residual_lgbm.py
Writes results/residual_lgbm_{curve,folds,summary,importance}.csv, oof/residual_lgbm.npz,
figures/residual_lgbm/*.png and submissions/residual_lgbm.csv (the better variant at its all-OOF lambda).
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE, OOF_DIR  # noqa: E402
from common import (FEATURES, ID, ROOT, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk,  # noqa: E402
                    write_submission)

ALC = ["alcohol"]
NOALC = [f for f in FEATURES if f != "alcohol"]
VARIANTS = {"noalc": NOALC, "all": FEATURES}
NICE = {"noalc": "g on the other ten (additive)", "all": "g on all 11 (interactions)"}
LAMBDAS = np.round(np.arange(0, 1.51, 0.1), 2)
RESULTS = ROOT / "results"
FIG = ROOT / "figures" / "residual_lgbm"


def lgbm():
    return LGBMRegressor(n_estimators=800, **LGBM_BASE)


def fit_parts(X, y, cols):
    f = lgbm().fit(X[ALC], y)
    g = lgbm().fit(X[cols], y - f.predict(X[ALC]))
    return f, g


def nested(score, y, labels, outer):
    return np.array([qwk(y[va], apply_thresholds(score[va], fit_thresholds(y[tr], score[tr], labels), labels))
                     for tr, va in outer])


def fit_qwk(y, score, labels):
    thr = fit_thresholds(y, score, labels)
    return qwk(y, apply_thresholds(score, thr, labels)), thr


def main():
    t0 = time.time()
    train, test = load_data()
    X, X_test, y = train[FEATURES], test[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    # ---------------------------------------------------------------- out-of-fold f and g
    f_oof, f_test = np.zeros(len(y)), np.zeros(len(X_test))
    g_oof = {v: np.zeros(len(y)) for v in VARIANTS}
    g_test = {v: np.zeros(len(X_test)) for v in VARIANTS}
    for tr, va in folds(y):
        for v, cols in VARIANTS.items():
            f, g = fit_parts(X.iloc[tr], y[tr], cols)
            g_oof[v][va] = g.predict(X.iloc[va][cols])
            g_test[v] += g.predict(X_test[cols]) / 5
        f_oof[va] = f.predict(X.iloc[va][ALC])  # f is identical across variants (same data, same seed)
        f_test += f.predict(X_test[ALC]) / 5
    OOF_DIR.mkdir(exist_ok=True)
    np.savez(OOF_DIR / "residual_lgbm.npz", f_oof=f_oof, f_test=f_test,
             **{f"g_{v}_oof": g_oof[v] for v in VARIANTS}, **{f"g_{v}_test": g_test[v] for v in VARIANTS})
    print(f"OOF fits done ({time.time() - t0:.0f}s)")

    ref = nested(np.load(OOF_DIR / "lgbm_reg.npz")["oof_score"], y, labels, outer)

    # ---------------------------------------------------------------- lambda curve and nested lambda choice
    curve, fold_rows, summary, lam_all = [], [], [], {}
    for v in VARIANTS:
        for lam in LAMBDAS:
            s = f_oof + lam * g_oof[v]
            q = nested(s, y, labels, outer)
            curve.append(dict(variant=v, lam=lam, qwk_mean=q.mean(), qwk_sd_over_folds=q.std(),
                              vs_lgbm_reg=(q - ref).mean(), vs_lgbm_reg_sd=(q - ref).std(),
                              folds_better_than_lgbm=int((q > ref).sum()),
                              rmse=float(np.sqrt(np.mean((s - y) ** 2)))))
        qs = []
        for k, (tr, va) in enumerate(outer, start=1):
            inner = [(lam, *fit_qwk(y[tr], f_oof[tr] + lam * g_oof[v][tr], labels)) for lam in LAMBDAS]
            lam, q_in, thr = max(inner, key=lambda t: t[1])
            q_out = qwk(y[va], apply_thresholds(f_oof[va] + lam * g_oof[v][va], thr, labels))
            qs.append(q_out)
            fold_rows.append(dict(variant=v, outer_fold=k, chosen_lambda=lam, qwk_inner=q_in, qwk_held_out=q_out,
                                  lgbm_reg_held_out=ref[k - 1]))
        q = np.array(qs)
        lam_all[v] = LAMBDAS[int(np.argmax([fit_qwk(y, f_oof + lam * g_oof[v], labels)[0] for lam in LAMBDAS]))]
        summary.append(dict(model=f"f + lambda*g, {NICE[v]}, lambda nested", qwk_mean=q.mean(),
                            qwk_sd_over_folds=q.std(), vs_lgbm_reg=(q - ref).mean(), vs_lgbm_reg_sd=(q - ref).std(),
                            folds_better_than_lgbm=int((q > ref).sum()),
                            lambdas=" ".join(f"{r['chosen_lambda']:g}" for r in fold_rows if r["variant"] == v),
                            lambda_all_oof=lam_all[v]))
    curve = pd.DataFrame(curve)
    for v in VARIANTS:
        r = curve[(curve.variant == v) & (curve.lam == 1.0)].iloc[0]
        summary.append(dict(model=f"f + g (lambda = 1), {NICE[v]}", **r[["qwk_mean", "qwk_sd_over_folds",
                                                                         "vs_lgbm_reg", "vs_lgbm_reg_sd",
                                                                         "folds_better_than_lgbm"]]))
    r = curve[curve.lam == 0].iloc[0]
    summary.append(dict(model="alcohol baseline only (lambda = 0)", **r[["qwk_mean", "qwk_sd_over_folds",
                                                                          "vs_lgbm_reg", "vs_lgbm_reg_sd"]]))
    summary.append(dict(model="lgbm_reg (reference)", qwk_mean=ref.mean(), qwk_sd_over_folds=ref.std(),
                        vs_lgbm_reg=0.0))
    summary = pd.DataFrame(summary)
    fold_df = pd.DataFrame(fold_rows)

    # ---------------------------------------------------------------- explanations on all of train
    imp_rows, contribs = [], {}
    for v, cols in VARIANTS.items():
        lam = lam_all[v]
        f, g = fit_parts(X, y, cols)
        base_f = f.predict(X[ALC])
        ex = shap.TreeExplainer(g)
        sv_g = ex.shap_values(X[cols])
        pred = base_f + lam * g.predict(X[cols])
        contrib = pd.DataFrame(0.0, index=X.index, columns=FEATURES)
        contrib[cols] = lam * sv_g
        contrib["alcohol"] += base_f - base_f.mean()
        base = base_f.mean() + lam * float(np.ravel(ex.expected_value)[0])
        err = np.abs(base + contrib.sum(1) - pred).max()
        thr = fit_thresholds(y, f_oof + lam * g_oof[v], labels)
        changed = apply_thresholds(base_f, thr, labels) != apply_thresholds(pred, thr, labels)
        print(f"{v}: lambda {lam:g}, SHAP additivity error {err:.1e}, "
              f"sd f {base_f.std():.3f}, sd lambda*g {(pred - base_f).std():.3f}, class changed {changed.mean():.3f}")
        imp = contrib.abs().mean()
        alc_in_g = float(np.abs(lam * sv_g[:, cols.index("alcohol")]).mean()) if "alcohol" in cols else 0.0
        for feat in FEATURES:
            imp_rows.append(dict(variant=v, feature=feat, mean_abs_contribution=imp[feat],
                                 from_g=alc_in_g if feat == "alcohol" else imp[feat]))
        imp_rows.append(dict(variant=v, feature="(stats)", lam=lam, sd_baseline=base_f.std(),
                             sd_correction=(pred - base_f).std(), share_class_changed=changed.mean()))
        contribs[v] = contrib
    imp_df = pd.DataFrame(imp_rows)

    RESULTS.mkdir(exist_ok=True)
    curve.to_csv(RESULTS / "residual_lgbm_curve.csv", index=False, float_format="%.6f")
    fold_df.to_csv(RESULTS / "residual_lgbm_folds.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS / "residual_lgbm_summary.csv", index=False, float_format="%.6f")
    imp_df.to_csv(RESULTS / "residual_lgbm_importance.csv", index=False, float_format="%.6f")

    # ---------------------------------------------------------------- submission: better nested variant
    best = max(VARIANTS, key=lambda v: summary.loc[summary.model.str.contains(NICE[v], regex=False)
                                                   & summary.model.str.endswith("nested"), "qwk_mean"].iloc[0])
    lam = lam_all[best]
    thr = fit_thresholds(y, f_oof + lam * g_oof[best], labels)
    path = write_submission(test[ID], apply_thresholds(f_test + lam * g_test[best], thr, labels), "residual_lgbm")
    print(f"submission: {best}, lambda {lam:g} -> {path}")

    # ---------------------------------------------------------------- figures
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for v, c in zip(VARIANTS, ["#257de0", "#2a9d8f"]):
        d = curve[curve.variant == v]
        ax.errorbar(d.lam, d.qwk_mean, yerr=d.qwk_sd_over_folds / np.sqrt(5), marker="o", ms=4, capsize=3,
                    color=c, label=NICE[v])
    ax.axhline(ref.mean(), color="#f47230", ls="--", lw=1)
    ax.text(LAMBDAS[-1], ref.mean(), "lgbm_reg", color="#f47230", ha="right", va="bottom")
    ax.set_xlabel("λ (weight on the residual model)")
    ax.set_ylabel("Nested-CV QWK (± SE over folds)")
    ax.set_title("Residual LightGBM: f(alcohol) + λ·g", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "lambda_curve.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, v in zip(axes, VARIANTS):
        d = imp_df[(imp_df.variant == v) & (imp_df.feature != "(stats)")].set_index("feature")
        d = d.sort_values("mean_abs_contribution")
        ax.barh(d.index, d.mean_abs_contribution, color=np.where(d.index == "alcohol", "#1f5fa8", "#84b9f3"),
                height=0.6)
        for i, x in enumerate(d.mean_abs_contribution):
            ax.text(x, i, f" {x:.3f}", va="center", fontsize=8)
        ax.set_title(f"{NICE[v]}, λ = {lam_all[v]:g}", loc="left", fontsize=10)
        ax.set_xlabel("mean |contribution| (quality points); alcohol = f + its share of λ·g")
    fig.tight_layout()
    fig.savefig(FIG / "importance.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(curve.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(fold_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(imp_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
