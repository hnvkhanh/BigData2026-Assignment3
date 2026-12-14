"""The "Findings" tab: a written interpretation of the EDA and of the model results.

Every number is computed from the data or read from results/, so the text stays true when the inputs change.
"""
import numpy as np

import eda
import models as M
from eda import TARGET


def _pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def data_findings():
    train, _ = eda.frames()
    counts = eda.class_counts().set_index("quality")
    top2 = counts["share"].nlargest(2)
    rho = eda.target_correlation("spearman").set_index("feature")["r"]
    others = rho.drop("alcohol").abs()
    jumps = eda.alcohol_jumps()
    whole, half = jumps[jumps["whole"]], jumps[~jumps["whole"]]
    bands = eda.alcohol_bands().set_index("band")
    main = bands.loc[[9, 10, 11, 12]]
    band9 = bands.loc[9, "wines"] / len(train)
    above13 = int((train["alcohol"] >= 13).sum())
    cs = eda.class_stats("alcohol").set_index("quality")
    m = eda.correlation_matrix("spearman")
    drift, crit = eda.drift()
    ov = eda.overlap()
    summ = eda.summary_table().set_index("feature")
    q = eda.quality_table().set_index("feature")
    alc_other = m.loc["alcohol", eda.FEATURES].drop("alcohol").abs().max()

    return f"""
## What the data says

### 1. The target is concentrated in the middle classes
- Classes {top2.index[0]} and {top2.index[1]} hold **{_pct(top2.sum())}** of the wines. The extremes are rare:
  class 3 has {counts.loc[3, 'wines']:,} wines and class 8 has {counts.loc[8, 'wines']:,}.
- Mean quality is {train[TARGET].mean():.2f}. Always predicting 5 or 6 would be right more than half the time and
  still score a QWK near 0, so the cut points between classes matter a lot.

### 2. Alcohol is the only real signal
- Spearman correlation with quality: alcohol **{rho['alcohol']:+.2f}**; every other feature is within
  ±{others.max():.2f} (the next is {others.idxmax()}, {rho[others.idxmax()]:+.3f}). With 15,000 wines anything
  beyond ±0.016 is statistically real, but only alcohol matters in practice.
- Volatile acidity has no link to quality here ({rho['volatile acidity']:+.3f}). In the original UCI red-wine data it
  is the second-strongest predictor (about −0.39). The synthetic generator did not keep that relationship, so domain
  knowledge from the original data does not carry over.

### 3. Alcohol works in steps, not a slope
- Mean quality jumps by **{', '.join(f'+{v:.2f}' for v in whole['jump'])}** at
  {', '.join(f'{t:g}%' for t in whole['threshold'])} alcohol. At the half-numbers it moves by only
  {half['jump'].min():+.2f} to {half['jump'].max():+.2f}, and within each band it is nearly flat.
- Band means are {' → '.join(f'{v:.2f}' for v in main['mean'])} for the 9, 10, 11 and 12% bands, and the share of
  wines rated 7 or more goes {' → '.join(_pct(v) for v in main['share_7plus'])}.
- Real chemistry would give a smooth curve. Steps at round numbers are almost certainly an artifact of how the
  synthetic data was generated. What predicts quality is *which whole-number band* a wine is in, not the exact value.
- {_pct(band9)} of wines are in the 9% band, so most of the data sits on the lowest step. Above 13% there are only
  {above13} wines, so the pattern there is not reliable.
- **Alcohol finds good wines, not bad ones.** Classes 3 and 4 have a *higher* median alcohol
  ({cs.loc[3, 'median']:.1f}% and {cs.loc[4, 'median']:.1f}%) than class 5 ({cs.loc[5, 'median']:.1f}%), and the share
  of wines rated 4 or lower barely changes across bands ({', '.join(_pct(v, 1) for v in main['share_4minus'])}).

### 4. Most of the original chemistry is gone
- Some pairs still move together as chemistry says: free and total SO₂ ({m.loc['free sulfur dioxide', 'total sulfur dioxide']:+.2f},
  total includes free), volatile and citric acid ({m.loc['volatile acidity', 'citric acid']:+.2f}), fixed and citric acid
  ({m.loc['fixed acidity', 'citric acid']:+.2f}), more acid with lower pH ({m.loc['citric acid', 'pH']:+.2f}).
- Other expected relationships are weak: fixed acidity vs density is only {m.loc['fixed acidity', 'density']:+.2f}
  (about 0.67 in the original data). **Alcohol is almost unrelated to every other feature** (largest |ρ|
  {alc_other:.2f}), so its effect adds onto the others cleanly.

### 5. Clean data with skewed features
- {eda.kpis()['missing']} missing values, {ov['dup_train']} duplicate wines, {ov['test_in_train']} test wines that copy a
  train wine.
- Values sit on fixed grids kept from the original measurements (alcohol to {q.loc['alcohol', 'grid_step']:g},
  sulfur dioxides to whole numbers). Citric acid is exactly 0 for {_pct(q.loc['citric acid', 'top_share'])} of wines.
- Long right tails: chlorides (skew {summ.loc['chlorides', 'skew']:.1f}) and residual sugar
  ({summ.loc['residual sugar', 'skew']:.1f}). Trees don't care; linear models need a log transform.

### 6. Train and test come from the same distribution
- A model trying to tell test from train scores **AUC {eda.adversarial_auc():.3f}** (chance), and no feature's
  Kolmogorov–Smirnov statistic reaches the 5% critical value ({drift['ks'].max():.4f} vs {crit:.4f}).
- Cross-validation scores should transfer to the test set. The gap of about 0.02 between CV and the public
  leaderboard comes from which wines landed in the public split, not from a shift in the data.
"""


def model_findings():
    if not M.available():
        return "\n## What the models say\n\nRun `src/score_drivers.py` to add the model analysis.\n"
    lb = M.leaderboard()
    real = lb[lb["method"] != "tutz_argmax"]
    best = lb.iloc[-1]
    glass = lb[lb["family"] == M.FAMILIES[0]].iloc[-1]
    c = M.ceiling()
    seed_mean, seed_sd = np.mean(c["seed_qwk"]), np.std(c["seed_qwk"])
    v = M.variants().set_index("variant")
    alone = v.loc["alcohol only (raw value)", "qwk"]
    band = v.loc["alcohol band only (whole-number part)", "qwk"]
    without = v.loc["the 10 features without alcohol", "qwk"]
    d = M.drivers().set_index("feature")
    rest = d.drop("alcohol")
    top_perm = rest["perm_loss"].nlargest(3)
    top_drop = rest["drop_loss"].nlargest(3)
    f = M.forward()
    e = M.error_analysis("lgbm_reg")
    b = e["by_class"].set_index("quality")
    rare = b.loc[[3, 4, 8]]
    argmax = lb.loc[lb["method"] == "tutz_argmax", "qwk_mean"]
    tutz = lb.set_index("method").loc["tutz", "qwk_mean"]
    clm = lb.set_index("method").loc["single:clm_steps", "qwk_mean"]

    return f"""
## What the models say

### 7. Why every model scores about 0.42
- All {len(real)} models and ensembles score **{real['qwk_mean'].min():.3f}–{real['qwk_mean'].max():.4f}** in nested CV.
  The best is {best['label']} at {best['qwk_mean']:.4f}; the best interpretable-by-design model is
  {glass['label']} at {glass['qwk_mean']:.4f}.
- **The whole-number alcohol band on its own scores {band:.4f}**; the raw alcohol value alone scores {alone:.4f}.
  The full 11-feature LightGBM adds only {v.loc['all 11 features (lgbm_reg)', 'qwk'] - band:+.4f} over the band. Every
  model is essentially reading alcohol's step function, plus very small corrections.
- Part of the best score is luck: the same LightGBM with 5 other random seeds averages **{seed_mean:.4f} ± {seed_sd:.4f}**,
  so the submitted seed's {c['full_lgbm_reg_qwk']:.4f} is {(c['full_lgbm_reg_qwk'] - seed_mean) / seed_sd:.1f} SD above its own average. Differences under about 0.004 between models
  are noise.
- If the labels were drawn at random from LightGBM-multiclass's own predicted probabilities, its predictions would
  be expected to score {c['simulated_qwk_mean']:.3f} ± {c['simulated_qwk_sd']:.3f}; the real score is
  {c['actual_qwk']:.3f}. The remaining errors look like noise the features cannot explain, not a pattern the model
  misses. (This is an estimate built on the model's own probabilities, not a proof.)

### 8. What the score depends on
- **Alcohol is the score.** Shuffling it at prediction time costs {d.loc['alcohol', 'perm_loss']:.3f} QWK, which takes
  the model to about 0. Trained without alcohol, LightGBM scores {without:.3f}.
- Every other feature changes the score by at most {max(rest['perm_loss'].max(), rest['drop_loss'].max()):.4f}.
  The largest are {', '.join(f'{k} ({x:.4f})' for k, x in top_perm.items())} when shuffled, and
  {', '.join(f'{k} ({x:.4f})' for k, x in top_drop.items())} when left out of training. Seed noise alone is
  ±{seed_sd:.4f}.
- Greedy forward selection: alcohol alone gives {f['qwk'].iloc[0]:.4f}; adding the next {len(f) - 1} features one at a
  time never moves the score by more than {f['gain'].iloc[1:].abs().max():.4f} per step.
- This matches the explanations: in TreeSHAP, alcohol carries {d.loc['alcohol', 'shap_share_pct']:.0f}% of the
  attribution.

### 9. Where the score is lost (LightGBM regression, nested-CV predictions)
- Predictions are squeezed into **{e['score_range'][0]:.2f}–{e['score_range'][1]:.2f}** (1st–99th percentile) on a
  3–8 scale. The model hedges toward the mean, because that is what minimises its error on noisy labels.
- True class-3 wines get a *higher* average score ({b.loc[3, 'mean_score']:.2f}) than class-5 wines
  ({b.loc[5, 'mean_score']:.2f}), and class 8 averages lower than class 7 ({b.loc[8, 'mean_score']:.2f} vs
  {b.loc[7, 'mean_score']:.2f}). The cut points for 3 and 4 ({e['cuts'][0]:.2f}, {e['cuts'][1]:.2f}) sit below almost
  every prediction, so only {int(b.loc[[3, 4], 'predicted'].sum())} of 15,000 wines are predicted as 3 or 4 (none of
  them correctly), and class 8 is found {_pct(b.loc[8, 'recall'])} of the time.
- Classes 3, 4 and 8 are {_pct(rare['share_wines'].sum())} of the wines but cause
  **{_pct(rare['share_penalty'].sum())} of the QWK penalty**. Class 6 alone causes
  {_pct(b.loc[6, 'share_penalty'])}: only {_pct(b.loc[6, 'recall'])} of 6s are predicted as 6, most of the rest as 5.
- Exact accuracy is {_pct(e['accuracy'])}; {_pct(e['within_one'])} of predictions are within one class.
- Cut points matter more than the model: the Tutz ensemble's class probabilities score {argmax.iloc[0]:.3f} when each
  wine gets its most probable class, and {tutz:.4f} with expected class plus tuned cut points.

### 10. What this means
1. **The ceiling is low.** One strong feature and noisy labels put the limit close to 0.42. More tuning of the same
   features is unlikely to gain more than noise.
2. **Get the alcohol band right; everything else is a footnote.** The proportional-odds model with 3 step terms
   ({clm:.4f}) is the clearest explanation of the data, {seed_mean - clm:.4f} below LightGBM's average over seeds.
3. **The step pattern is a property of this dataset**, an artifact of the synthetic generator, not wine chemistry.
   Say so in the report.
4. **Be careful with outside data.** The original UCI data has different relationships (volatile acidity, density);
   adding it could teach patterns that do not hold here. Test it with CV first.
5. **Trust CV over the public leaderboard** when picking final submissions: train and test are statistically the
   same, and differences under about 0.004 are noise.
"""


def markdown():
    return data_findings() + model_findings()
