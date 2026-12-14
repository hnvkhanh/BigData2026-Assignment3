"""E15: three research questions, each with a dedicated test.

Q1  Feature importance. Which chemical measurements contribute most to predicted quality?
    Seven importance measures side by side (Spearman with quality, mutual information, LightGBM TreeSHAP share,
    EBM term share, permutation and drop-column QWK loss from E13, CLM coefficient), plus how well the measures
    agree on the ranking of the ten non-alcohol features (Kendall tau between every pair of measures).

Q2  Nonlinear alcohol. Does alcohol raise quality only up to a certain concentration?
    Raw data: mean quality per 0.5 % bin with 95 % CIs; Welch tests of the top of the range (>= 13 %) against
    12.0-12.9 %; hinge regressions quality ~ alcohol + max(alcohol - k, 0) for knots k (slope after the knot).
    Model: LightGBM partial dependence and mean TreeSHAP of alcohol per bin.

Q3  Acidity x residual sugar. Does the combination matter more than either feature on its own?
    (a) LightGBM SHAP interaction values on 4,000 rows: rank of every acid x sugar pair among all 55 pairs.
    (b) Variance in quality left after alcohol band, explained by sugar alone, acid alone, both additively, and
        their full 5x5 quintile grid (interaction), with the F test of the interaction.
    (c) Nested-CV QWK of LightGBM under interaction constraints: fully additive; additive + acid x sugar pairs
        allowed; all interactions (lgbm_reg); and lgbm_reg + a sugar/acid ratio feature. 6 seeds; a shuffled copy of
        the ratio is the control for the column-sampling side effect.

Writes results/rq_importance.csv, rq_importance_agreement.csv, rq_alcohol_bins.csv, rq_alcohol_tests.csv,
rq_interactions.csv, rq_acid_sugar_anova.csv, rq_acid_sugar_models.csv and figures/research/*.png.
Usage:  python src/research_questions.py      (about 3 minutes on 28 cores)
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "research"
ACIDS = ["fixed acidity", "volatile acidity", "citric acid", "pH"]
SUGAR = "residual sugar"
SEEDS = [42, 0, 1, 2, 3, 4]
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e7e7e7"


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- Q1 importance
def q1_importance(X, y):
    imp = pd.DataFrame(index=FEATURES)
    imp["spearman"] = [stats.spearmanr(X[f], y)[0] for f in FEATURES]
    imp["mutual_info"] = mutual_info_regression(X, y, random_state=42, n_neighbors=5)
    imp["shap_share_pct"] = pd.read_csv(RESULTS / "shap_importance_lgbm.csv", index_col=0)["share_pct"]
    ebm = pd.read_csv(RESULTS / "ebm_terms.csv")
    imp["ebm_share_pct"] = ebm[ebm.kind == "main"].set_index("term")["share_pct"]
    drv = pd.read_csv(RESULTS / "score_drivers.csv", index_col=0)
    imp["perm_loss"] = drv["perm_loss"]
    imp["drop_loss"] = drv["drop_loss"]
    clm = pd.read_csv(RESULTS / "ontram_hybrid_coefs.csv", index_col=0)
    imp["clm_coef"] = clm["clm"].reindex(FEATURES)
    imp["clm_significant"] = ((clm["clm_ci_low"] > 0) | (clm["clm_ci_high"] < 0)).reindex(FEATURES)

    # ranking by magnitude for every measure, and how the measures agree on the 10 non-alcohol features
    measures = ["spearman", "mutual_info", "shap_share_pct", "ebm_share_pct", "perm_loss", "drop_loss", "clm_coef"]
    mag = imp[measures].abs()
    imp["mean_rank"] = mag.rank(ascending=False).mean(axis=1)
    imp = imp.sort_values("mean_rank")
    rest = mag.drop(index="alcohol")
    agree = pd.DataFrame(index=measures, columns=measures, dtype=float)
    for a, b in combinations(measures, 2):
        agree.loc[a, b] = agree.loc[b, a] = stats.kendalltau(rest[a], rest[b])[0]
    for m in measures:
        agree.loc[m, m] = 1.0
    return imp, agree


# ---------------------------------------------------------------- Q2 alcohol
def mean_ci(v):
    m, s = v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return m, m - 1.96 * s, m + 1.96 * s


def q2_alcohol(X, y, model, sv):
    a = X["alcohol"].to_numpy()
    edges = np.arange(8.5, 14.51, 0.5)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a >= lo) & (a < hi)
        if m.sum() < 2:
            continue
        mean, low, high = mean_ci(y[m])
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_quality=mean, ci_low=low, ci_high=high,
                         mean_shap=sv[m, FEATURES.index("alcohol")].mean()))
    bins = pd.DataFrame(rows)

    # partial dependence of the fitted model on a fine grid
    grid = np.arange(8.5, 14.01, 0.1)
    sample = X.sample(3000, random_state=0)
    pd_curve = []
    for g in grid:
        s = sample.copy()
        s["alcohol"] = g
        pd_curve.append(model.predict(s).mean())
    pdp = pd.DataFrame({"alcohol": grid, "partial_dependence": pd_curve})

    tests = []
    top, ref = y[a >= 13], y[(a >= 12) & (a < 13)]
    for name, r in [("12.0-12.9", ref), ("12.5-12.9", y[(a >= 12.5) & (a < 13)])]:
        t = stats.ttest_ind(top, r, equal_var=False)
        tests.append(dict(test=f">=13 vs {name}", n_a=len(top), mean_a=top.mean(), n_b=len(r), mean_b=r.mean(),
                          diff=top.mean() - r.mean(), stat=t.statistic, p=t.pvalue))
    # Mann-Whitney as a check that the result does not hinge on the normal approximation (n=43)
    u = stats.mannwhitneyu(top, ref)
    tests.append(dict(test=">=13 vs 12.0-12.9 (Mann-Whitney)", n_a=len(top), mean_a=top.mean(), n_b=len(ref),
                      mean_b=ref.mean(), diff=top.mean() - ref.mean(), stat=u.statistic, p=u.pvalue))
    # hinge regressions: slope before and after knot k
    for k in (11.0, 11.5, 12.0, 12.5, 13.0):
        D = np.column_stack([np.ones_like(a), a, np.maximum(a - k, 0)])
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        resid = y - D @ beta
        sigma2 = resid @ resid / (len(y) - 3)
        cov = sigma2 * np.linalg.inv(D.T @ D)
        after = beta[1] + beta[2]
        se_after = np.sqrt(cov[1, 1] + cov[2, 2] + 2 * cov[1, 2])
        tests.append(dict(test=f"hinge at {k}", n_a=int((a >= k).sum()), mean_a=beta[1], n_b=None,
                          mean_b=after, diff=beta[2], stat=after / se_after,
                          p=2 * stats.norm.sf(abs(after / se_after))))
    return bins, pdp, pd.DataFrame(tests)


# ---------------------------------------------------------------- Q3 acidity x sugar
def shap_interactions(model, X):
    import shap
    sample = X.sample(4000, random_state=1)
    iv = shap.TreeExplainer(model).shap_interaction_values(sample)
    strength = np.abs(iv).mean(axis=0)
    rows = [dict(a=FEATURES[i], b=FEATURES[j], mean_abs=2 * strength[i, j])  # off-diagonal split in two halves
            for i, j in combinations(range(len(FEATURES)), 2)]
    pairs = pd.DataFrame(rows).sort_values("mean_abs", ascending=False).reset_index(drop=True)
    pairs["rank"] = np.arange(1, len(pairs) + 1)
    pairs["acid_x_sugar"] = [(p.a in ACIDS and p.b == SUGAR) or (p.b in ACIDS and p.a == SUGAR)
                             for p in pairs.itertuples()]
    main = np.diag(strength)
    pairs["share_of_total_pct"] = 100 * pairs["mean_abs"] / (main.sum() + pairs["mean_abs"].sum())
    return pairs


def r2(design, target):
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    return 1 - resid @ resid / ((target - target.mean()) @ (target - target.mean())), resid @ resid


def dummies(codes):
    return pd.get_dummies(codes, drop_first=True).to_numpy(float)


def acid_sugar_anova(X, y):
    band = np.floor(X["alcohol"]).clip(9, 13)
    base = np.column_stack([np.ones(len(y)), dummies(band)])
    resid_y = y - base @ np.linalg.lstsq(base, y, rcond=None)[0]  # quality with the alcohol step removed
    sq = pd.qcut(X[SUGAR], 5, labels=False, duplicates="drop")
    rows = []
    for acid in ACIDS:
        aq = pd.qcut(X[acid], 5, labels=False, duplicates="drop")
        one = np.ones((len(y), 1))
        r2_sugar, _ = r2(np.hstack([one, dummies(sq)]), resid_y)
        r2_acid, _ = r2(np.hstack([one, dummies(aq)]), resid_y)
        r2_add, rss_add = r2(np.hstack([one, dummies(sq), dummies(aq)]), resid_y)
        cell = aq.astype(str) + "_" + sq.astype(str)
        r2_int, rss_int = r2(np.hstack([one, dummies(cell)]), resid_y)
        df_add = 1 + 4 + 4
        df_int = cell.nunique()
        df_num, df_den = df_int - df_add, len(y) - df_int
        F = ((rss_add - rss_int) / df_num) / (rss_int / df_den)
        rows.append(dict(acid=acid, r2_sugar_pct=100 * r2_sugar, r2_acid_pct=100 * r2_acid,
                         r2_additive_pct=100 * r2_add, r2_interaction_pct=100 * r2_int,
                         interaction_gain_pct=100 * (r2_int - r2_add), F=F, df=df_num,
                         p=stats.f.sf(F, df_num, df_den)))
    out = pd.DataFrame(rows)
    out["p_bonferroni"] = (out["p"] * len(ACIDS)).clip(upper=1)
    return out


def nested_qwk(score, y, labels, outer):
    return np.array([qwk(y[va], apply_thresholds(score[va], fit_thresholds(y[tr], score[tr], labels), labels))
                     for tr, va in outer])


def constrained_models(X, y):
    labels = np.sort(np.unique(y))
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    base_folds = folds(y)
    idx = {f: i for i, f in enumerate(FEATURES)}
    singles = [[i] for i in range(len(FEATURES))]
    Xr = X.copy()
    Xr["sugar/acid ratio"] = X[SUGAR] / X["fixed acidity"]
    # control: the same column shuffled. Any extra column changes colsample_bytree draws, so a gain from the
    # ratio only counts if the shuffled copy does not show it too.
    Xs = Xr.copy()
    Xs["sugar/acid ratio"] = np.random.default_rng(7).permutation(Xr["sugar/acid ratio"].to_numpy())
    variants = {
        "additive (no interactions)": (X, singles),
        "additive + acid x sugar pairs": (X, singles + [[idx[a], idx[SUGAR]] for a in ACIDS]),
        "additive + all pairs with alcohol": (X, singles + [[i, idx["alcohol"]] for i in range(len(FEATURES))
                                                             if i != idx["alcohol"]]),
        "all interactions (lgbm_reg)": (X, None),
        "lgbm_reg + sugar/acid ratio": (Xr, None),
        "lgbm_reg + shuffled ratio (control)": (Xs, None),
    }
    rows = []
    for seed in SEEDS:
        for name, (data, cons) in variants.items():
            params = dict(LGBM_BASE, random_state=seed)
            if cons is not None:
                params["interaction_constraints"] = cons
            score = np.zeros(len(y))
            for tr, va in base_folds:
                m = LGBMRegressor(n_estimators=800, **params).fit(data.iloc[tr], y[tr])
                score[va] = m.predict(data.iloc[va])
            q = nested_qwk(score, y, labels, outer)
            rows.append(dict(variant=name, seed=seed, qwk=q.mean(), **{f"fold{i}": v for i, v in enumerate(q)}))
        print(f"  seed {seed} done")
    res = pd.DataFrame(rows)
    ref = res[res.variant == "additive (no interactions)"].set_index("seed")["qwk"]
    res["vs_additive"] = res["qwk"] - res["seed"].map(ref)
    ref = res[res.variant == "all interactions (lgbm_reg)"].set_index("seed")["qwk"]
    res["vs_lgbm_reg"] = res["qwk"] - res["seed"].map(ref)
    return res


# ---------------------------------------------------------------- figures
def plot_importance(imp):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    order = imp.index[::-1]
    panels = [("shap_share_pct", "TreeSHAP share (%)"), ("ebm_share_pct", "EBM term share (%)"),
              ("perm_loss", "QWK lost when shuffled")]
    for ax, (col, title) in zip(axes, panels):
        vals = imp.loc[order, col]
        ax.barh(range(len(order)), vals, color=[BLUE if f == "alcohol" else "#84b9f3" for f in order], height=0.6)
        ax.set_xscale("log" if col != "perm_loss" else "symlog", **({} if col != "perm_loss" else
                                                                       {"linthresh": 1e-3}))
        ax.set_title(title, fontsize=10)
        style(ax)
    axes[0].set_yticks(range(len(order)), order)
    fig.suptitle("Q1: alcohol dominates every importance measure (log scale); the order of the rest is unstable",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "q1_importance.png", dpi=150)
    plt.close(fig)


def plot_alcohol(bins, pdp):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    mid = (bins.lo + bins.hi) / 2
    ax.errorbar(mid, bins.mean_quality, yerr=[bins.mean_quality - bins.ci_low, bins.ci_high - bins.mean_quality],
                fmt="o", color=BLUE, ms=6, capsize=3, lw=1.5)
    for x, yv, n in zip(mid, bins.ci_high, bins.n):
        ax.annotate(f"n={n}", (x, yv), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7,
                    color="#5c5c5c")
    ax.set_xlabel("alcohol (%), 0.5 % bins")
    ax.set_ylabel("mean quality (95 % CI)")
    ax.set_title("Raw data", fontsize=10)
    style(ax)
    ax = axes[1]
    ax.plot(pdp.alcohol, pdp.partial_dependence, color=BLUE, lw=2)
    ax.set_xlabel("alcohol (%)")
    ax.set_ylabel("predicted quality (partial dependence)")
    ax.set_title("LightGBM (lgbm_reg) partial dependence", fontsize=10)
    style(ax)
    fig.suptitle("Q2: quality rises in steps up to 12-13 % alcohol, then falls back (only 43 wines above 13 %)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "q2_alcohol.png", dpi=150)
    plt.close(fig)


def plot_acid_sugar(pairs, anova, models):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    top = pairs.head(12).iloc[::-1]
    show = pd.concat([top, pairs[pairs.acid_x_sugar & (pairs["rank"] > 12)]]).drop_duplicates()
    show = show.sort_values("mean_abs")
    ax.barh(range(len(show)), show.mean_abs, color=[ORANGE if s else "#84b9f3" for s in show.acid_x_sugar],
            height=0.6)
    ax.set_yticks(range(len(show)), [f"#{r}  {a} x {b}" for r, a, b in zip(show["rank"], show.a, show.b)],
                  fontsize=7.5)
    ax.set_xlabel("mean |SHAP interaction| (quality points)")
    ax.set_title("Pair interaction strength (orange = acid x sugar)", fontsize=10)
    style(ax)

    ax = axes[1]
    x = np.arange(len(anova))
    w = 0.2
    for k, (col, lab, c) in enumerate([("r2_sugar_pct", "sugar", "#c9dcf5"), ("r2_acid_pct", "acid", "#84b9f3"),
                                       ("r2_additive_pct", "sugar + acid", BLUE),
                                       ("r2_interaction_pct", "sugar x acid grid", ORANGE)]):
        ax.bar(x + (k - 1.5) * w, anova[col], w, label=lab, color=c)
    ax.set_xticks(x, [a.split()[0] for a in anova.acid], fontsize=8)
    ax.set_xlabel("acid measure (quintiles) x residual sugar (quintiles)")
    ax.set_ylabel("% variance explained (after alcohol band)")
    ax.set_title("Quintile models of the alcohol-free residual", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    style(ax)

    ax = axes[2]
    s = models.groupby("variant", sort=False)["vs_additive"].agg(["mean", "std"])
    ax.barh(range(len(s)), s["mean"], xerr=s["std"], color=[ORANGE if "sugar" in v else BLUE for v in s.index],
            height=0.6, capsize=3)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(s)), s.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("nested QWK gain vs fully additive\n(mean and SD over 6 seeds)")
    ax.set_title("What allowing interactions buys", fontsize=10)
    style(ax)
    fig.suptitle("Q3: acidity x residual sugar is among the weakest interactions and adds nothing to the score",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "q3_acid_sugar.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()

    print("Q1 importance")
    imp, agree = q1_importance(X, y)
    imp.to_csv(RESULTS / "rq_importance.csv", float_format="%.5f")
    agree.to_csv(RESULTS / "rq_importance_agreement.csv", float_format="%.3f")
    print(imp.round(4).to_string())
    off = agree.values[np.triu_indices(len(agree), 1)]
    print(f"Kendall tau between measures on the 10 non-alcohol features: median {np.median(off):.2f}, "
          f"range {off.min():.2f} to {off.max():.2f}")

    print("\nfit lgbm_reg on all rows (for Q2 partial dependence and Q3 SHAP interactions)")
    model = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X, y)
    sv = model.predict(X, pred_contrib=True)[:, :-1]

    print("Q2 alcohol")
    bins, pdp, tests = q2_alcohol(X, y, model, sv)
    bins.to_csv(RESULTS / "rq_alcohol_bins.csv", index=False, float_format="%.4f")
    pdp.to_csv(RESULTS / "rq_alcohol_pdp.csv", index=False, float_format="%.4f")
    tests.to_csv(RESULTS / "rq_alcohol_tests.csv", index=False, float_format="%.5g")
    print(bins.round(3).to_string())
    print(tests.round(4).to_string())
    print(pdp[pdp.alcohol.round(1).isin([9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 14.0])].round(3).to_string())

    print("\nQ3 acidity x sugar")
    pairs = shap_interactions(model, X)
    pairs.to_csv(RESULTS / "rq_interactions.csv", index=False, float_format="%.6f")
    print(pairs.head(8).round(5).to_string())
    print(pairs[pairs.acid_x_sugar].round(5).to_string())
    anova = acid_sugar_anova(X, y)
    anova.to_csv(RESULTS / "rq_acid_sugar_anova.csv", index=False, float_format="%.5g")
    print(anova.round(4).to_string())
    models = constrained_models(X, y)
    models.to_csv(RESULTS / "rq_acid_sugar_models.csv", index=False, float_format="%.5f")
    print(models.groupby("variant", sort=False)[["qwk", "vs_additive", "vs_lgbm_reg"]].agg(["mean", "std"]).round(4).to_string())

    plot_importance(imp)
    plot_alcohol(bins, pdp)
    plot_acid_sugar(pairs, anova, models)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
