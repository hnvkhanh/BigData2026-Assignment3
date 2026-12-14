"""E33: LightGBM ensemble of four models split by feature set, explained with SHAP.

Four base models, all with the regularised LightGBM settings of lgbm_reg / lgbm_clf (LGBM_BASE, E06):
    split_reg_alc     LightGBM regression, alcohol only
    split_reg_noalc   LightGBM regression, the other ten features
    split_clf_alc     LightGBM multiclass, alcohol only        (score = expected class)
    split_clf_noalc   LightGBM multiclass, the other ten features (score = expected class)

They use the same 5 folds as every other base model (oof/<name>.npz). The combiners from ensemble.py (avg,
NNLS, hill climbing) are scored with the same nested CV (outer StratifiedKFold(5, random_state=2026)), next
to the full-feature lgbm_reg and lgbm_clf from oof/.

Because each model sees either alcohol or the other ten features, never both, any linear blend is additive:
    score(x) = f_alcohol(alcohol) + g(other ten)
so the ensemble cannot use alcohol x chemistry interactions, and its SHAP values split cleanly:
    alcohol            gets all of the alcohol-only models' contribution (exact: one-feature model)
    the other features get the no-alcohol models' contributions
SHAP for the blend = weighted sum of the members' SHAP values (each divided by that member's OOF sd).
Each member's SHAP values add up exactly to its score minus its own base value, so the blend's values add up
exactly to blend score - blend base (the weighted sum of the members' bases):
    split_*_alc       exact: a one-feature model's whole deviation from the background mean goes to alcohol
    split_reg_noalc   path-dependent TreeSHAP (exact; base = mean training prediction). The interventional mode
                      casts to float32, which moved predictions by up to 0.014 because the split thresholds sit
                      on exact data values
    split_clf_noalc   permutation SHAP on the expected-class function, against a background sample of training
                      wines (exact additivity, sampled orderings);
                      TreeSHAP's multiclass probability mode was not additive here (error 0.2)

Usage:  python src/split_ensemble.py [--force] [--n-explain 1000] [--overwrite]

Outputs:
    oof/split_*.npz                                  base-model OOF and test predictions
    results/split_ensemble_cv.csv                    nested-CV QWK per method, paired difference vs lgbm_reg
    results/split_ensemble_weights.csv               blend weights fitted on all OOF rows
    results/split_ensemble_shap_importance.csv       mean |SHAP| per feature: blend and each member
    submissions/ens_split_nnls.csv                   NNLS blend of the four models
    figures/split_ensemble/*.png                     importance, member importance, beeswarm, dependence, local
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE, OOF_DIR, expected_class, run_cv  # noqa: E402
from common import (FEATURES, ID, ROOT, SEED, SUBMISSIONS, TARGET, apply_thresholds, load_data, qwk,  # noqa: E402
                    write_submission)
import ensemble as ens  # noqa: E402
from explain_shap import BLUE, BLUE_DARK, GRID, RED, TEXT, TEXT_2, plot_beeswarm, plot_dependence  # noqa: E402

ALC = ["alcohol"]
NOALC = [f for f in FEATURES if f != "alcohol"]
MEMBERS = {  # name -> (kind, feature list)
    "split_reg_alc": ("reg", ALC),
    "split_reg_noalc": ("reg", NOALC),
    "split_clf_alc": ("clf", ALC),
    "split_clf_noalc": ("clf", NOALC),
}
NICE = {"split_reg_alc": "regression, alcohol only", "split_reg_noalc": "regression, no alcohol",
        "split_clf_alc": "classifier, alcohol only", "split_clf_noalc": "classifier, no alcohol"}
RESULTS = ROOT / "results"
FIG = ROOT / "figures" / "split_ensemble"


def make_model(kind):
    from lightgbm import LGBMClassifier, LGBMRegressor
    if kind == "reg":
        return LGBMRegressor(n_estimators=800, **LGBM_BASE)
    return LGBMClassifier(n_estimators=600, **LGBM_BASE)


def member_score(model, kind, X, labels):
    return model.predict(X) if kind == "reg" else expected_class(model.predict_proba(X), labels)


def make_fit(kind, cols):
    def fit(X_tr, y_tr, X_list, labels):
        target = y_tr if kind == "reg" else np.searchsorted(labels, y_tr)
        m = make_model(kind).fit(X_tr[cols], target)
        if kind == "reg":
            return [(m.predict(X[cols]), None) for X in X_list]
        return [(expected_class(p := m.predict_proba(X[cols]), labels), p) for X in X_list]
    return fit


# ---------------------------------------------------------------- nested CV of the blends
def nested_cv(models, y, labels):
    """Same protocol as ensemble.py; also keeps per-fold scores for paired comparisons."""
    four = list(MEMBERS)
    pairs = dict(reg=["split_reg_alc", "split_reg_noalc"], clf=["split_clf_alc", "split_clf_noalc"],
                 alc=["split_reg_alc", "split_clf_alc"])

    methods = {f"single:{m}": (four + ["lgbm_reg", "lgbm_clf"], ens.comb_single(m))
               for m in four + ["lgbm_reg", "lgbm_clf"]}
    methods |= {"avg (4 split)": (four, ens.comb_avg), "nnls (4 split)": (four, ens.comb_nnls),
                "hill (4 split)": (four, ens.comb_hill)}
    methods |= {f"nnls ({k} pair)": (v, ens.comb_nnls) for k, v in pairs.items()}
    methods |= {"nnls (4 split + lgbm_reg + lgbm_clf)": (four + ["lgbm_reg", "lgbm_clf"], ens.comb_nnls)}

    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    scores = {}
    for name, (names, comb) in methods.items():
        sub = {k: models[k] for k in names}
        fs = []
        for tr, va in outer:
            predict, thr, _ = ens.fit(sub, tr, y[tr], labels, comb)
            fs.append(qwk(y[va], apply_thresholds(predict("oof", va), thr, labels)))
        scores[name] = np.array(fs)
        print(f"{name:40s} nested-CV QWK {np.mean(fs):.4f} +/- {np.std(fs):.4f}")
    ref = scores["single:lgbm_reg"]
    rows = [dict(method=k, qwk_mean=v.mean(), qwk_std=v.std(), vs_lgbm_reg=(v - ref).mean(),
                 vs_lgbm_reg_sd=(v - ref).std(), folds_better_than_lgbm_reg=int((v > ref).sum()))
            for k, v in scores.items()]
    return pd.DataFrame(rows).sort_values("qwk_mean", ascending=False).reset_index(drop=True), methods


# ---------------------------------------------------------------- SHAP
def explain(train, test, labels, weights, stats, n_explain, n_background):
    """SHAP values of the NNLS blend on n_explain test wines, in units of the blend score (quality points)."""
    y = train[TARGET].to_numpy()
    rng = np.random.default_rng(SEED)
    bg = train[FEATURES].iloc[rng.choice(len(train), n_background, replace=False)]
    X_ex = test.set_index(ID)[FEATURES].iloc[np.sort(rng.choice(len(test), n_explain, replace=False))]

    member_sv, member_pred, member_base = {}, {}, {}
    for name, (kind, cols) in MEMBERS.items():
        t0 = time.time()
        m = make_model(kind).fit(train[cols], y if kind == "reg" else np.searchsorted(labels, y))
        f = (lambda X, m=m, kind=kind, cols=cols: member_score(m, kind, pd.DataFrame(X, columns=cols), labels))
        pred, base = f(X_ex[cols]), f(bg[cols]).mean()
        sv = np.zeros((len(X_ex), len(FEATURES)))
        idx = [FEATURES.index(c) for c in cols]
        if len(cols) == 1:  # one feature: its Shapley value is the whole deviation from the mean
            sv[:, idx[0]] = pred - base
            how = "exact (single feature)"
        elif kind == "reg":
            # path-dependent TreeSHAP: exact. The interventional mode casts the data to float32, and LightGBM's
            # split thresholds sit exactly on data values, which moved predictions by up to 0.014.
            ex = shap.TreeExplainer(m)
            sv[:, idx] = ex.shap_values(X_ex[cols])
            base = float(np.ravel(ex.expected_value)[0])
            how = "TreeSHAP (path-dependent)"
        else:
            ex = shap.PermutationExplainer(f, shap.maskers.Independent(bg[cols], max_samples=n_background))
            sv[:, idx] = ex(X_ex[cols], max_evals=2 * len(cols) * 10 + 1, silent=True).values
            how = "permutation SHAP"
        err = np.abs(base + sv.sum(1) - pred).max()
        print(f"  {name:16s} {how:24s} additivity error {err:.1e}  ({time.time() - t0:.0f}s)")
        member_sv[name], member_pred[name], member_base[name] = sv, pred, base

    # blend score = mean(y) + sum_m w_m (s_m - mu_m) / sd_m   (NNLS was fitted on y - mean(y))
    scale = {m: weights[m] / stats[m][1] for m in MEMBERS}
    sv = sum(scale[m] * member_sv[m] for m in MEMBERS)
    pred = y.mean() + sum(scale[m] * (member_pred[m] - stats[m][0]) for m in MEMBERS)
    base = y.mean() + sum(scale[m] * (member_base[m] - stats[m][0]) for m in MEMBERS)
    print(f"  blend additivity error {np.abs(base + sv.sum(1) - pred).max():.1e}")
    scaled_members = {m: scale[m] * member_sv[m] for m in MEMBERS}  # each member's share, in blend units
    raw_members = member_sv  # each member on its own scale (quality points / expected class)
    return X_ex, sv, pred, base, scaled_members, raw_members


def plot_importance_split(imp, path):
    imp = imp.sort_values("blend")
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    left = np.zeros(len(imp))
    colours = {"split_reg_alc": BLUE_DARK, "split_clf_alc": "#84b9f3", "split_reg_noalc": BLUE,
               "split_clf_noalc": "#9fd3c7"}
    for m, c in colours.items():
        ax.barh(imp.index, imp[m], left=left, color=c, height=0.6, label=NICE[m])
        left += imp[m].to_numpy()
    for i, v in enumerate(imp.blend):
        ax.text(v, i, f" {v:.3f}", va="center", color=TEXT_2, fontsize=8.5)
    ax.set_xlabel("mean |SHAP value| in the blend  (quality points)")
    ax.set_title("NNLS blend of 4 split LightGBM models: global importance, by member", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_members(raw, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, name in zip(axes, ["split_reg_noalc", "split_clf_noalc"]):
        v = pd.Series(np.abs(raw[name]).mean(0), index=FEATURES).drop("alcohol").sort_values()
        ax.barh(v.index, v, color=BLUE, height=0.6)
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.3f}", va="center", color=TEXT_2, fontsize=8)
        ax.set_title(f"{NICE[name]} (own scale)", loc="left", fontsize=10)
        ax.set_xlabel("mean |SHAP value|")
        ax.grid(axis="y", visible=False)
    fig.suptitle("The no-alcohol members on their own: what they use to stand in for alcohol", x=0.01,
                 ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_local(sv, scaled, X, base, pred, cls, rows, path):
    fig, axes = plt.subplots(1, len(rows), figsize=(5.0 * len(rows), 4.4), sharex=True)
    for ax, r in zip(axes, rows):
        order = np.argsort(np.abs(sv[r]))
        vals = sv[r][order]
        names = [f"{X.columns[j]} = {X.iloc[r, j]:g}" for j in order]
        ax.barh(names, vals, color=[BLUE if v > 0 else RED for v in vals], height=0.6)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
        alc = scaled["split_reg_alc"][r].sum() + scaled["split_clf_alc"][r].sum()
        ax.set_title(f"test id {X.index[r]}\nbase {base:.2f} -> score {pred[r]:.2f} -> class {cls[r]}\n"
                     f"alcohol models {alc:+.2f}, others {sv[r].sum() - alc:+.2f}",
                     loc="left", fontsize=9)
        ax.set_xlabel("contribution (quality points)")
    fig.suptitle("NNLS split blend: local explanations   (blue raises the predicted quality, red lowers it)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="refit the base models even if oof/split_*.npz exist")
    ap.add_argument("--n-explain", type=int, default=1000, help="test wines to explain")
    ap.add_argument("--n-background", type=int, default=100, help="training wines in the SHAP background")
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/ens_split_nnls.csv")
    args = ap.parse_args()

    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))

    for name, (kind, cols) in MEMBERS.items():
        if args.force or not (OOF_DIR / f"{name}.npz").exists():
            run_cv(name, make_fit(kind, cols), X, y, X_test, labels)
    models = ens.load_oof(list(MEMBERS) + ["lgbm_reg", "lgbm_clf"])

    print("\nOOF correlations between member scores:")
    print(pd.DataFrame({m: models[m]["oof_score"] for m in models}).corr().round(2).to_string())

    print()
    res, methods = nested_cv(models, y, labels)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "split_ensemble_cv.csv", index=False)
    print("\n" + res.to_string(index=False, float_format="%.4f"))

    # final NNLS blend of the four split models, fitted on all OOF rows
    four = {m: models[m] for m in MEMBERS}
    all_rows = np.arange(len(y))
    predict, thr, weights = ens.fit(four, all_rows, y, labels, ens.comb_nnls)
    stats = ens.fit_stats(four, list(four), all_rows)
    wtab = pd.DataFrame([dict(model=m, weight=weights[m], oof_mean=stats[m][0], oof_sd=stats[m][1],
                              weight_per_unit=weights[m] / stats[m][1]) for m in MEMBERS])
    wtab.to_csv(RESULTS / "split_ensemble_weights.csv", index=False)
    print("\nNNLS weights (on z-scores; weight_per_unit = per point of the member's own score):")
    print(wtab.round(4).to_string(index=False))
    print("cut points:", np.round(thr, 3))

    test_pred = apply_thresholds(predict("test", None), thr, labels)
    path = SUBMISSIONS / "ens_split_nnls.csv"
    if path.exists() and not args.overwrite:
        print(f"\n{path.name} exists, not overwriting (use --overwrite)")
    else:
        write_submission(test[ID], test_pred, "ens_split_nnls")
        print(f"\nwrote {path.name}; test class counts {pd.Series(test_pred).value_counts().sort_index().to_dict()}")

    # SHAP
    print(f"\nSHAP on {args.n_explain} test wines, background {args.n_background} training wines:")
    X_ex, sv, pred, base, scaled, raw = explain(train, test, labels, weights, stats, args.n_explain,
                                                args.n_background)
    cls = apply_thresholds(pred - y.mean(), thr, labels)  # the cut points were fitted on the centred score
    imp = pd.DataFrame({m: np.abs(scaled[m]).mean(0) for m in MEMBERS}, index=FEATURES)
    imp.insert(0, "blend", np.abs(sv).mean(0))
    imp.insert(1, "blend_share_pct", 100 * imp.blend / imp.blend.sum())
    for m in ["split_reg_noalc", "split_clf_noalc"]:
        imp[f"{m}_own_scale"] = np.abs(raw[m]).mean(0)
    imp = imp.sort_values("blend", ascending=False)
    imp.to_csv(RESULTS / "split_ensemble_shap_importance.csv", float_format="%.5f")
    print(imp[["blend", "blend_share_pct"]].round(4).to_string())
    alc_part = np.abs(scaled["split_reg_alc"].sum(1) + scaled["split_clf_alc"].sum(1))
    rest_part = np.abs(sv.sum(1) - scaled["split_reg_alc"].sum(1) - scaled["split_clf_alc"].sum(1))
    print(f"mean |alcohol-model part| {alc_part.mean():.3f}, mean |no-alcohol-model part| {rest_part.mean():.3f}")

    FIG.mkdir(parents=True, exist_ok=True)
    plot_importance_split(imp, FIG / "importance.png")
    plot_members(raw, FIG / "members_noalc.png")
    plot_beeswarm(sv, X_ex, FIG / "beeswarm.png", "NNLS split blend: SHAP values per wine (test sample)")
    plot_dependence(sv, X_ex, list(imp.index[:4]), FIG / "dependence.png",
                    "NNLS split blend: how the top 4 features move the prediction (line = binned mean)")
    rows = [int(np.argmin(pred)), int(np.argsort(pred)[len(pred) // 2]), int(np.argmax(pred))]
    plot_local(sv, scaled, X_ex, base, pred, cls, rows, FIG / "local.png")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
