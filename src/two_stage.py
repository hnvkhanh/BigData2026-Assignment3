"""Two-stage model: compress the 10 non-alcohol features into one score, then combine it with alcohol (E14).

Motivation (E13): in the 11-feature LightGBM, alcohol carries almost the whole score and the other 10 features add
about 0.003 QWK. Here they are forced to speak first:

    stage 1   LightGBM on the 10 features without alcohol  ->  `other score`
    stage 2   a model on [alcohol, other score]            ->  quality

Leakage: stage 2 must be trained on stage-1 predictions the stage-1 model did not see the label of. Inside each base
fold, stage 1 is run as an inner 5-fold CV on the training rows (out-of-fold `other score` to train stage 2), then
refitted on all training rows to score the validation rows and the test set.

Variants:
    two_stage          stage 1 predicts quality; stage 2 is LightGBM on [alcohol, other score]
    two_stage_resid    stage 1 predicts what alcohol cannot: quality minus the mean quality of the wine's
                       whole-number alcohol band (band means from the training rows); stage 2 as above
    two_stage_linear   stage 1 as two_stage; stage 2 is a linear regression on the 3 alcohol steps (>= 10, 11, 12)
                       and the other score, so quality = intercept + steps + b * other score (glass box)
    lgbm_additive      one LightGBM, but with interaction constraints: a tree may split on alcohol or on the other
                       10 features, never both. Prediction = f(alcohol) + g(other 10), fitted jointly (backfitting),
                       so g learns what the other features add *given* alcohol
    lgbm_reg           baseline: the 11-feature LightGBM of base_models.py
    alcohol_only       baseline: LightGBM on alcohol alone

Each is run with 6 LightGBM seeds (42 = the submitted lgbm_reg seed, and 0-4) and scored with the nested CV of
ensemble.py. Besides QWK it measures how much the non-alcohol features contribute:
    other_share     mean |contribution of the 10 features together| / (that + mean |alcohol contribution|),
                    from TreeSHAP (LightGBM pred_contrib) or the linear terms, in quality points
    other_perm      QWK lost when the other features are shuffled in the validation rows (the other score for the
                    two-stage models; all 10 columns together, same row order, for lgbm_reg)

It also checks whether the other-feature score just re-encodes alcohol: its correlation with alcohol and the R^2
of the alcohol band on it (other_corr_alcohol, other_r2_alcohol_band), and its spread (other_sd, quality points).

Writes results/two_stage.csv (per variant and seed), results/two_stage_summary.csv, oof/<variant>.npz (seed 42,
for the two-stage variants and lgbm_additive) and figures/two_stage/*.png.
Usage:  python src/two_stage.py          (about 3 minutes)
"""
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE, OOF_DIR  # noqa: E402
from common import FEATURES, ROOT, SEED, TARGET, alcohol_steps, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "two_stage"
OTHER = [f for f in FEATURES if f != "alcohol"]
SEEDS = [42, 0, 1, 2, 3, 4]
VARIANTS = ["two_stage", "two_stage_resid", "two_stage_linear", "lgbm_additive", "lgbm_reg", "alcohol_only"]
# Stage 2 sees only 2 columns; colsample_bytree=0.7 would give every tree a single column (no interactions).
STAGE2 = dict(colsample_bytree=1.0)


def lgbm(seed, **kw):
    return LGBMRegressor(n_estimators=800, **(LGBM_BASE | {"random_state": seed} | kw))


def band_means(alcohol, y):
    band = np.floor(np.asarray(alcohol) + 1e-9)
    s = pd.Series(y).groupby(band).mean()
    return lambda a: pd.Series(np.floor(np.asarray(a) + 1e-9)).map(s).fillna(np.mean(y)).to_numpy()


def stage1(X_tr, target, X_eval, y_strat, seed):
    """Out-of-fold stage-1 scores for the training rows, and a refit on all of them for each X in X_eval."""
    oof = np.zeros(len(X_tr))
    for itr, iva in folds(y_strat, seed=SEED + 1):
        oof[iva] = lgbm(seed).fit(X_tr.iloc[itr], target[itr]).predict(X_tr.iloc[iva])
    m = lgbm(seed).fit(X_tr, target)
    return oof, [m.predict(X) for X in X_eval]


def run(variant, seed, X, y, X_test, base_folds, rng):
    n = len(y)
    score, perm, test = np.zeros(n), np.zeros(n), np.zeros(len(X_test))
    other_score = np.full(n, np.nan)
    c_alc, c_other, coefs = [], [], []
    for tr, va in base_folds:
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        shuffle = rng.permutation(len(va))
        if variant in ("lgbm_reg", "lgbm_additive", "alcohol_only"):
            cols = ["alcohol"] if variant == "alcohol_only" else FEATURES
            ai = cols.index("alcohol")
            kw = {"interaction_constraints": [[ai], [i for i in range(len(cols)) if i != ai]]} \
                if variant == "lgbm_additive" else {}
            m = lgbm(seed, **kw).fit(Xtr[cols], y[tr])
            score[va] = m.predict(Xva[cols])
            test += m.predict(X_test[cols]) / len(base_folds)
            contrib = m.predict(Xva[cols], pred_contrib=True)[:, :-1]
            alc = contrib[:, ai]
            oth = contrib.sum(1) - alc
            if variant != "alcohol_only":
                other_score[va] = oth  # the other features' part of the prediction
            Xp = Xva[cols].copy()
            if variant != "alcohol_only":  # shuffle the 10 other columns together, keeping their joint distribution
                Xp[OTHER] = Xp[OTHER].to_numpy()[shuffle]
            perm[va] = m.predict(Xp)
        else:
            if variant == "two_stage_resid":
                bm = band_means(Xtr["alcohol"], y[tr])
                target = y[tr] - bm(Xtr["alcohol"])
            else:
                target = y[tr].astype(float)
            s_tr, (s_va, s_te) = stage1(Xtr[OTHER], target, [Xva[OTHER], X_test[OTHER]], y[tr], seed)
            other_score[va] = s_va

            if variant == "two_stage_linear":
                def design(Xp, s):
                    return np.column_stack([alcohol_steps(Xp), s])
                m = LinearRegression().fit(design(Xtr, s_tr), y[tr])
                score[va] = m.predict(design(Xva, s_va))
                test += m.predict(design(X_test, s_te)) / len(base_folds)
                perm[va] = m.predict(design(Xva, s_va[shuffle]))
                steps_tr = alcohol_steps(Xtr) @ m.coef_[:3]
                alc = alcohol_steps(Xva) @ m.coef_[:3] - steps_tr.mean()
                oth = m.coef_[3] * (s_va - s_tr.mean())
                coefs.append(np.r_[m.intercept_, m.coef_])
            else:
                Z = lambda Xp, s: pd.DataFrame({"alcohol": Xp["alcohol"].to_numpy(), "other score": s})  # noqa: E731
                m = lgbm(seed, **STAGE2).fit(Z(Xtr, s_tr), y[tr])
                score[va] = m.predict(Z(Xva, s_va))
                test += m.predict(Z(X_test, s_te)) / len(base_folds)
                perm[va] = m.predict(Z(Xva, s_va[shuffle]))
                contrib = m.predict(Z(Xva, s_va), pred_contrib=True)
                alc, oth = contrib[:, 0], contrib[:, 1]
        c_alc.append(np.abs(alc).mean())
        c_other.append(np.abs(oth).mean())
    return dict(score=score, perm=perm, test=test, other_score=other_score, c_alc=np.mean(c_alc),
                c_other=np.mean(c_other), coefs=np.mean(coefs, 0) if coefs else None)


def main():
    t0 = time.time()
    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    base_folds = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    def nested(score, eval_score=None):
        eval_score = score if eval_score is None else eval_score
        out = []
        for tr, va in outer:
            thr = fit_thresholds(y[tr], score[tr], labels)
            out.append(qwk(y[va], apply_thresholds(eval_score[va], thr, labels)))
        return np.array(out)

    rows, keep = [], {}
    for seed in SEEDS:
        for v in VARIANTS:
            r = run(v, seed, X, y, X_test, base_folds, np.random.default_rng(seed))
            q = nested(r["score"])
            qp = nested(r["score"], r["perm"])
            row = {"variant": v, "seed": seed, "qwk": q.mean(), "qwk_sd": q.std(),
                   "other_share": r["c_other"] / (r["c_other"] + r["c_alc"]),
                   "other_contrib": r["c_other"], "alcohol_contrib": r["c_alc"], "other_perm": (q - qp).mean(),
                   "folds": q}
            if not np.isnan(r["other_score"]).all():
                o = r["other_score"]
                # does the other-feature score just re-encode alcohol? (stage 1 never sees alcohol, so it may learn
                # proxies for it, which are redundant once alcohol enters stage 2)
                band = pd.get_dummies(np.floor(X["alcohol"].to_numpy() + 1e-9)).to_numpy(float)
                row |= {"other_qwk": nested(o).mean(), "other_sd": o.std(),
                        "other_corr_alcohol": np.corrcoef(o, X["alcohol"])[0, 1],
                        "other_r2_alcohol_band": LinearRegression().fit(band, o).score(band, o)}
            if r["coefs"] is not None:
                row |= dict(zip(["intercept", "b_alc_ge_10", "b_alc_ge_11", "b_alc_ge_12", "b_other_score"],
                                r["coefs"]))
            rows.append(row)
            keep[(v, seed)] = r
            print(f"seed {seed:2d} {v:17s} QWK {q.mean():.4f}  other share {row['other_share']:.1%}  "
                  f"other perm-loss {row['other_perm']:+.4f}  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    base = res[res["variant"] == "lgbm_reg"].set_index("seed")["folds"]
    res["vs_lgbm_reg"] = [(r.folds - base[r.seed]).mean() for r in res.itertuples()]
    res["vs_lgbm_reg_sd"] = [(r.folds - base[r.seed]).std() for r in res.itertuples()]
    RESULTS.mkdir(exist_ok=True)
    res.drop(columns="folds").to_csv(RESULTS / "two_stage.csv", index=False)

    agg = {"qwk": ["mean", "std"], "vs_lgbm_reg": ["mean", "std", lambda s: int((s > 0).sum())],
           "other_share": "mean", "other_contrib": "mean", "alcohol_contrib": "mean", "other_perm": "mean"}
    summ = res.groupby("variant", sort=False).agg(agg)
    summ.columns = ["qwk_mean_over_seeds", "qwk_sd_over_seeds", "vs_lgbm_reg_mean", "vs_lgbm_reg_sd_over_seeds",
                    "seeds_better_than_lgbm_reg", "other_share", "other_contrib", "alcohol_contrib", "other_perm"]
    for c in ("other_qwk", "other_sd", "other_corr_alcohol", "other_r2_alcohol_band", "b_other_score"):
        if c in res:
            summ[c] = res.groupby("variant", sort=False)[c].mean()
    summ.reset_index().to_csv(RESULTS / "two_stage_summary.csv", index=False)
    print("\n" + summ.to_string(float_format=lambda v: f"{v:.4f}"))

    # seed-42 predictions, in the oof/ format, so ensemble.py and the dashboard can use them
    for v in ("two_stage", "two_stage_resid", "two_stage_linear", "lgbm_additive"):
        r = keep[(v, 42)]
        np.savez(OOF_DIR / f"{v}.npz", oof_score=r["score"], test_score=r["test"])

    figures(res, keep, X, y)
    print(f"done in {time.time() - t0:.0f}s")


def figures(res, keep, X, y):
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = {"two_stage": "two-stage", "two_stage_resid": "two-stage, residual target",
             "two_stage_linear": "two-stage, linear stage 2", "lgbm_additive": "LightGBM, alcohol + others additive",
             "lgbm_reg": "LightGBM, 11 features", "alcohol_only": "alcohol only"}
    order = ["alcohol_only", "two_stage", "two_stage_resid", "two_stage_linear", "lgbm_additive", "lgbm_reg"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, col, title in zip(axes, ["qwk", "other_share", "other_perm"],
                              ["Nested-CV QWK (dots = seeds)", "Share of the prediction from the other 10 features",
                               "QWK lost when the other features are shuffled"]):
        for i, v in enumerate(order):
            vals = res.loc[res["variant"] == v, col]
            ax.scatter(vals, [i] * len(vals), color="#257de0", s=28, alpha=0.7, edgecolor="white", linewidth=1)
            ax.plot([vals.mean()] * 2, [i - 0.3, i + 0.3], color="#191919", lw=1.5)
        ax.set_yticks(range(len(order)), [names[v] for v in order])
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", color="#e7e7e7")
        ax.spines[["top", "right", "left"]].set_visible(False)
        if col == "other_share":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIGURES / "comparison.png", dpi=150)
    plt.close(fig)

    # stage-2 effect of the other score inside each alcohol band (seed 42, out-of-fold values)
    r = keep[("two_stage", 42)]
    band = np.floor(X["alcohol"].to_numpy() + 1e-9)
    s = r["other_score"]
    bins = np.quantile(s, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(bins, s, side="right") - 1, 0, 9)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#84b9f3", "#257de0", "#1b64be", "#0f4a96"]
    for b, c in zip([9, 10, 11, 12], colors):
        mask = band == b
        x = [s[mask & (idx == k)].mean() for k in range(10)]
        yy = [y[mask & (idx == k)].mean() for k in range(10)]
        ax.plot(x, yy, "-o", color=c, lw=2, ms=5, label=f"alcohol {b}.x %")
    ax.set_xlabel("Stage-1 score from the 10 non-alcohol features (out of fold, deciles)")
    ax.set_ylabel("Mean true quality")
    ax.set_title("Does the other-feature score add to alcohol in every band?", fontsize=11, loc="left")
    ax.grid(color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES / "other_score_by_band.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
