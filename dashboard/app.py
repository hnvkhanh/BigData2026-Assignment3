"""Exploratory data analysis dashboard for the HW3 wine-quality data (Plotly Dash).

Run from the repo root:
    .venv/Scripts/python dashboard/app.py            # then open http://127.0.0.1:8050
    .venv/Scripts/python dashboard/app.py --port 8060 --debug
A tab and theme can be opened from the URL: http://127.0.0.1:8050/?tab=models&theme=dark
(tabs: findings, overview, explorer, correlations, alcohol, quality, classes, models, experiments).

Tabs: written findings, overview, a single-feature explorer, correlations, the alcohol step effect, data quality /
train-vs-test drift, each feature by quality class (with the E16 class analysis), the models (leaderboard, what the
score depends on, error analysis), and the experiments E15-E28 (research questions, class imbalance, ordinal losses,
alcohol-routed hierarchies, alcohol interactions, UCI vs competition data, router cut points, a class-5/6
specialist, class 5 vs rest, a single decision tree, and a Keras MLP explained with FACE). Every chart has a "Table view" with the numbers behind it.
The model and experiment tabs read results/ written by src/score_drivers.py and the experiment scripts listed in
dashboard/experiments.py.
"""
import argparse
from urllib.parse import parse_qs

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, dash_table, dcc, html
from dash.dash_table.Format import Format, Scheme, Sign, Trim

import charts
import eda
import experiments as X
import findings
import models as M
from eda import FEATURES, TARGET

GRAPH_CONFIG = {"displaylogo": False, "displayModeBar": "hover",
                "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
                "toImageButtonOptions": {"format": "png", "scale": 2}}
FONT = charts.FONT


# ------------------------------------------------------------------------------------------------ building blocks
def num(v, spec):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "–"
    return format(v, spec) if spec else str(v)


def span(lo, hi):
    return f"{lo:.6g}–{hi:.6g}"


def table_view(df, formats=None):
    """A plain table of the numbers behind a chart (the accessible twin of the chart)."""
    formats = formats or {}
    numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in df.columns]
    head = html.Thead(html.Tr([html.Th(c, className="num" if n else None) for c, n in zip(df.columns, numeric)]))
    body = html.Tbody([html.Tr([html.Td(num(v, formats.get(c)), className="num" if n else None)
                                for c, v, n in zip(df.columns, row, numeric)])
                       for row in df.astype(object).itertuples(index=False)])
    return html.Div(html.Table([head, body], className="tv"), className="tv-scroll")


def card(title, sub, graph_id=None, table_id=None, wide=False, sub_id=None, title_id=None, body=None):
    children = [html.H3(title, id=title_id) if title_id else html.H3(title),
                html.P(sub, className="sub", id=sub_id) if sub_id else html.P(sub, className="sub")]
    if graph_id:
        children.append(dcc.Graph(id=graph_id, config=GRAPH_CONFIG))
    if body is not None:
        children.append(body)
    if table_id:
        children.append(html.Details([html.Summary("Table view"), html.Div(id=table_id)], className="tv-wrap"))
    return html.Div(children, className="card wide" if wide else "card")


def tile(label, value, note=None):
    kids = [html.Div(label, className="tile-label"), html.Div(value, className="tile-value")]
    if note:
        kids.append(html.Div(note, className="tile-note"))
    return html.Div(kids, className="tile")


def control(label, component):
    return html.Div([html.Label(label, className="control-label"), component], className="control")


def data_table(df, columns, page_size=None):
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=columns, sort_action="native", style_as_list_view=True,
        page_size=page_size or len(df), style_table={"overflowX": "auto"},
        style_cell={"backgroundColor": "var(--surface)", "color": "var(--ink)", "fontFamily": FONT,
                    "fontSize": 13, "padding": "6px 8px", "border": "none",
                    "borderBottom": "1px solid var(--grid)", "fontVariantNumeric": "tabular-nums",
                    "textAlign": "right"},
        style_header={"backgroundColor": "var(--surface)", "color": "var(--ink-2)", "fontWeight": 600,
                      "borderBottom": "1px solid var(--axis)", "whiteSpace": "normal"},
        style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ("feature",)],
    )


def col(name, cid, kind="sig", digits=4, signed=False):
    if kind == "text":
        return {"name": name, "id": cid}
    if kind == "pct":
        fmt = Format(precision=digits, scheme=Scheme.percentage)
    elif kind == "int":
        fmt = Format(precision=0, scheme=Scheme.fixed).group(True)
    elif kind == "fixed":
        fmt = Format(precision=digits, scheme=Scheme.fixed, sign=Sign.positive if signed else Sign.default)
    else:
        fmt = Format(precision=digits, scheme=Scheme.decimal, trim=Trim.yes)
    return {"name": name, "id": cid, "type": "numeric", "format": fmt}


TAB_STYLE = {"backgroundColor": "transparent", "color": "var(--ink-2)", "border": "none",
             "borderBottom": "1px solid var(--grid)", "padding": "10px 18px", "fontFamily": FONT, "fontSize": 14}
TAB_SELECTED = {**TAB_STYLE, "color": "var(--ink)", "fontWeight": 600, "borderBottom": "2px solid var(--accent)"}


def tab(label, value, children):
    return dcc.Tab(label=label, value=value, children=children, style=TAB_STYLE, selected_style=TAB_SELECTED)


# ------------------------------------------------------------------------------------------------ static findings
K = eda.kpis()
COUNTS = eda.class_counts()
TOP2 = COUNTS.nlargest(2, "wines")
RHO = eda.target_correlation("spearman").set_index("feature")["r"]
STRONGEST = RHO.abs().idxmax()
NEXT = RHO.drop(STRONGEST).abs().max()
JUMPS = eda.alcohol_jumps()
WHOLE, HALF = JUMPS[JUMPS["whole"]], JUMPS[~JUMPS["whole"]]
DRIFT, CRIT = eda.drift()
N_DRIFT = int((DRIFT["ks"] > CRIT).sum())
AUC = eda.adversarial_auc()
OVERLAP = eda.overlap()
_TS = M.RESULTS / "two_stage_summary.csv"
LGBM_REG_6 = (float(pd.read_csv(_TS).set_index("variant").loc["lgbm_reg", "qwk_mean_over_seeds"])
              if _TS.exists() else 0.4197)  # lgbm_reg, mean of 6 seeds (E14)

# ------------------------------------------------------------------------------------------------ layout
overview_tab = html.Div(className="grid", children=[
    card(f"Classes {TOP2['quality'].min()} and {TOP2['quality'].max()} hold "
         f"{TOP2['share'].sum():.0%} of the wines",
         "Wines per quality class in train. The extreme classes are rare: "
         f"class 3 has {COUNTS.loc[COUNTS.quality == 3, 'wines'].item():,} wines and class 8 has "
         f"{COUNTS.loc[COUNTS.quality == 8, 'wines'].item():,}.",
         "g-class", "t-class"),
    card(f"{STRONGEST.capitalize()} is the only strong signal (ρ = {RHO[STRONGEST]:+.2f}); every other feature "
         f"is within ±{NEXT:.2f}",
         "Spearman correlation of each feature with quality in train. Blue: higher values go with higher "
         "quality. Red: with lower quality. The 95% interval of each value is about ±0.016.",
         "g-tcorr", "t-tcorr"),
    card("Summary statistics (train)",
         "Click a column header to sort. Skew above 1 marks a long right tail (chlorides, residual sugar, "
         "sulphates, the sulfur dioxides). ρ is the Spearman correlation with quality.", wide=True,
         body=data_table(eda.summary_table(), [
             col("Feature", "feature", "text"), col("Mean", "mean"), col("SD", "sd"), col("Min", "min"),
             col("25%", "p25"), col("Median", "median"), col("75%", "p75"), col("Max", "max"),
             col("Skew", "skew", "fixed", 2), col("Distinct values", "unique", "int"),
             col("ρ with quality", "rho_quality", "fixed", 3, signed=True)])),
])

explorer_tab = html.Div([
    html.Div(className="controls", children=[
        control("Feature", dcc.Dropdown(FEATURES, "alcohol", id="feature", clearable=False,
                                        style={"width": 260})),
        control("Bins (about)", html.Div(dcc.Slider(10, 80, 5, value=40, id="bins",
                                                    marks={v: str(v) for v in (10, 25, 40, 60, 80)}),
                                         style={"width": 300})),
        control("Range", dcc.RadioItems([{"label": "1st–99th percentile", "value": "clip"},
                                         {"label": "Full range", "value": "full"}], "clip", id="range",
                                        inline=True)),
    ]),
    html.Div(className="grid", children=[
        card("Distribution: train vs test", "", "g-density", "t-density", sub_id="s-density"),
        card("Distribution by quality class",
             "Box: middle 50% of wines in each class, line = median, dashed line = mean, whiskers = 1.5 IQR. "
             "A shift across classes means the feature separates them.", "g-box", "t-box"),
        card("Mean quality across the feature's range", "", "g-binned", "t-binned", sub_id="s-binned"),
        card("Quality mix across the feature's range",
             "Share of each quality class in each bin (classes 3 and 4 merged; bins with under 30 wines left "
             "out). One blue ramp runs from class 3–4 to class 8; the higher the class, the more it stands out "
             "from the background.", "g-comp", "t-comp"),
    ]),
])

correlations_tab = html.Div([
    html.Div(className="controls", children=[
        control("Correlation", dcc.RadioItems([{"label": "Spearman (rank)", "value": "spearman"},
                                               {"label": "Pearson (linear)", "value": "pearson"}],
                                              "spearman", id="method", inline=True)),
        control("2-D view: x", dcc.Dropdown(FEATURES, "alcohol", id="fx", clearable=False, style={"width": 230})),
        control("2-D view: y", dcc.Dropdown(FEATURES, "total sulfur dioxide", id="fy", clearable=False,
                                            style={"width": 230})),
        control("2-D bins (about)", html.Div(dcc.Slider(8, 40, 4, value=20, id="bins2d",
                                                        marks={v: str(v) for v in (8, 16, 24, 32, 40)}),
                                             style={"width": 260})),
    ]),
    html.Div(className="grid", children=[
        card("Correlation matrix", "Lower triangle, train. Values of |r| ≥ 0.2 are printed. The bottom row is "
             "the correlation with quality. The strong pairs are chemistry: total SO2 includes free SO2, and more "
             "acid means lower pH.", "g-corr", "t-corr"),
        card("Mean quality on a 2-D grid", "", "g-biv", "t-biv", sub_id="s-biv"),
        card("Strongest feature pairs", "The 10 pairs with the largest |r| (quality excluded).",
             body=html.Div(id="t-pairs")),
    ]),
])

alcohol_tab = html.Div(className="grid", children=[
    card("Quality rises in steps at 10, 11 and 12% alcohol, and is nearly flat within each band",
         "Mean quality at each alcohol value (0.1% grid; values with under 30 wines left out), with 95% "
         "interval. Orange: the mean of each whole-number band. Dashed lines mark the band edges. "
         "This step shape is probably an artifact of the synthetic data generator.",
         "g-alc", "t-alc", wide=True),
    card(f"The jumps are +{WHOLE['jump'].min():.2f} to +{WHOLE['jump'].max():.2f} at whole numbers and "
         f"{HALF['jump'].min():+.2f} to {HALF['jump'].max():+.2f} at half-numbers",
         "Mean quality of wines in the 0.2% just above a threshold minus the 0.2% just below it. The "
         "half-numbers are a control: if alcohol acted smoothly, they would jump as much as the whole numbers.",
         "g-jumps", "t-jumps"),
    card("Whole-number alcohol bands", "Band 9 = 9.0–9.9% alcohol. Share of class ≥ 7 rises from band to band.",
         body=table_view(eda.alcohol_bands().drop(columns="enough").rename(columns={
             "band": "band (%)", "share_7plus": "share quality ≥ 7", "share_4minus": "share quality ≤ 4",
             "mean": "mean quality"}),
             {"wines": ",", "mean quality": ".2f", "share quality ≥ 7": ".1%", "share quality ≤ 4": ".1%"})),
])

findings_tab = html.Div(html.Div(dcc.Markdown(findings.markdown(), className="findings"), className="card"),
                        className="findings-wrap")


def models_layout():
    if not M.available():
        return html.Div(card("Model analysis not computed yet",
                             "Run  .venv/Scripts/python src/score_drivers.py  (about 2 minutes), then restart the "
                             "dashboard."), className="grid")
    lb, c, v = M.leaderboard(), M.ceiling(), M.variants().set_index("variant")
    best = lb.iloc[-1]
    seed_mean, seed_sd = np.mean(c["seed_qwk"]), np.std(c["seed_qwk"])
    band = v.loc["alcohol band only (whole-number part)", "qwk"]
    d = M.drivers().set_index("feature")
    rest = d.drop("alcohol")
    rest_max = max(rest["perm_loss"].max(), rest["drop_loss"].max())
    f = M.forward()
    real = lb[lb["method"] != "tutz_argmax"]
    return html.Div([
        html.Div(className="kpi-row", children=[
            tile("Best nested-CV QWK", f"{best['qwk_mean']:.4f}",
                 f"{best['label']} · public LB {M.PUBLIC_LB.get(best['method'], float('nan')):.4f}"),
            tile("Same model, 5 other seeds", f"{seed_mean:.4f}", f"± {seed_sd:.4f}: the noise from the seed alone"),
            tile("Alcohol band alone", f"{band:.4f}", "one feature: the whole-number part of alcohol"),
            tile("Without alcohol", f"{v.loc['the 10 features without alcohol', 'qwk']:.3f}", "the other 10 features"),
            tile("If the probabilities were right", f"{c['simulated_qwk_mean']:.3f}",
                 f"± {c['simulated_qwk_sd']:.3f}; actual {c['actual_qwk']:.3f} (LightGBM multiclass)"),
        ]),
        html.Div(className="grid", children=[
            card(f"Every model scores {real['qwk_mean'].min():.2f}–{real['qwk_mean'].max():.2f}, about what the "
                 f"alcohol band alone gets ({band:.4f})",
                 "Nested-CV QWK of every base model and ensemble (src/ensemble.py: cut points fitted on 4/5 of the "
                 "out-of-fold rows, scored on the other 1/5). The fold-to-fold spread (± 1 SD) is wider than most gaps "
                 "between models.", "g-lb", "t-lb", wide=True),
            card(f"Shuffling alcohol wipes out the score (−{d.loc['alcohol', 'perm_loss']:.3f}); no other feature "
                 f"costs more than {rest['perm_loss'].max():.4f}",
                 "Permutation importance on the score: the full LightGBM model, with one feature shuffled in the "
                 "validation rows (5 repeats), scored with the same nested CV.", "g-perm", "t-perm"),
            card(f"The other ten features each change the score by at most {rest_max:.4f}",
                 "Zoom on the ten features without alcohol. Blue: QWK lost when the feature is shuffled. Orange: QWK "
                 "lost when LightGBM is retrained without it. The dashed line is the spread from the random seed "
                 "alone.", "g-zoom", "t-zoom"),
            card(f"After alcohol, adding features moves the score by at most {f['gain'].iloc[1:].abs().max():.4f} "
                 "per step",
                 "Greedy forward selection: start from nothing, and at each step add the feature that raises the "
                 "nested-CV QWK most. The curve is flat within noise after the first step.", "g-fwd", "t-fwd"),
            card("The whole-number alcohol band alone comes within "
                 f"{v.loc['all 11 features (lgbm_reg)', 'qwk'] - band:.4f} of the full model",
                 "LightGBM regression on different feature sets, same CV. 'Alcohol band' is floor(alcohol), so it "
                 "only knows the 9, 10, 11 and 12% steps.", "g-var", "t-var"),
        ]),
        html.H2("Error analysis for one model", className="section"),
        html.P("Each wine's class comes from cut points fitted on the other 4/5 of the wines, so these predictions "
               "score exactly the nested-CV QWK.", className="sub"),
        html.Div(className="controls", children=[
            control("Model", dcc.Dropdown([{"label": M.label(m), "value": m} for m in M.oof_models()], "lgbm_reg",
                                          id="model", clearable=False, style={"width": 420})),
        ]),
        html.Div(id="model-tiles", className="kpi-row"),
        html.Div(className="grid", children=[
            card("The model's score overlaps heavily between classes", "", "g-sbc", "t-sbc", sub_id="s-sbc"),
            card("Where each true class ends up",
                 "Row = true class, cell = share of that class predicted as each class. A perfect model has 100% on "
                 "the diagonal.", "g-cm", "t-cm"),
            card("Which classes cost the score", "", "g-shares", "t-shares", sub_id="s-shares", wide=True),
        ]),
    ])


quality_tab = html.Div([
    html.Div(className="kpi-row", children=[
        tile("Missing values", f"{K['missing']:,}", "train + test"),
        tile("Duplicate wines in train", f"{OVERLAP['dup_train']:,}", "same 11 feature values"),
        tile("Test wines also in train", f"{OVERLAP['test_in_train']:,}", "exact match on all features"),
        tile("Train-vs-test AUC", f"{AUC:.3f}", "0.5 = a model cannot tell them apart"),
    ]),
    html.Div(className="grid", children=[
        card("No feature's distribution differs between train and test" if N_DRIFT == 0 else
             f"{N_DRIFT} feature(s) differ between train and test",
             "Two-sample Kolmogorov–Smirnov statistic per feature (the largest gap between the two cumulative "
             "distributions). Bars left of the dashed line are not significant at 5%.", "g-ks", "t-ks"),
        card("Per-feature checks", "Grid step: the spacing the values sit on (the data keeps the rounding of "
             "the original measurements). Mode: the most common value. IQR outliers: share of train more than "
             "1.5 IQR outside the quartiles. No feature has missing values.",
             body=data_table(eda.quality_table(), [
                 col("Feature", "feature", "text"), col("Distinct train", "unique_train", "int"),
                 col("Distinct test", "unique_test", "int"), col("Grid step", "grid_step"),
                 col("Mode", "top_value"), col("Mode share", "top_share", "pct", 1),
                 col("IQR outliers", "outliers", "pct", 1),
                 col("Test outside train range", "test_outside_train", "int")])),
        card("Every feature, train vs test", "Share of wines per bin, 1st–99th percentile of train. The two lines "
             "overlap almost everywhere: test is drawn from the same distribution.", "g-multi", "t-multi",
             wide=True),
    ]),
])

def missing(part):
    return card("Results not computed yet",
                f"Run  .venv/Scripts/python {X.SCRIPTS[part]}  then restart the dashboard.")


def classes_layout():
    kids = [
        html.Div(className="controls", children=[
            control("Feature", dcc.Dropdown(FEATURES, "alcohol", id="cfeature", clearable=False,
                                            style={"width": 260})),
            control("Bins (about)", html.Div(dcc.Slider(10, 60, 5, value=30, id="cbins",
                                                        marks={v: str(v) for v in (10, 20, 30, 40, 60)}),
                                             style={"width": 300})),
            control("Range", dcc.RadioItems([{"label": "1st–99th percentile", "value": "clip"},
                                             {"label": "Full range", "value": "full"}], "clip", id="crange",
                                            inline=True)),
        ]),
        html.Div(className="grid", children=[
            card("Average feature value by quality class",
                 "Cell labels are raw feature means. Color shows how many standard deviations each class mean is "
                 "above (blue) or below (red) that feature's overall mean, making features on different scales "
                 "comparable.", "g-class-average", "t-class-average", wide=True),
            card("", "Share of each class's own wines in each bin, so the rare classes (87 wines in class 3) and "
                 "the common ones (6,307 in class 5) are on one scale. Classes 3 and 4 are merged (546 wines). "
                 "One blue ramp runs from 3–4 (lightest in light mode) to 8.", "g-cdens", "t-cdens", wide=True,
                 title_id="h-cdens"),
            card("Each class against all wines",
                 "Blue bars: the class's distribution. Dashed line: all wines. Where the bars sit right of the line, "
                 "the class has higher values than the average wine.", "g-csm", None, wide=True),
            card("", "Mean of the feature per class, with its 95% interval (dashed line: all wines). Classes 3 and 8 "
                 "are small, so their intervals are wide.", "g-cmean", "t-cmean", title_id="h-cmean"),
        ]),
    ]
    if not X.available("classes"):
        return html.Div(kids + [html.Div(missing("classes"), className="grid")])
    ovr = X.read("class_one_vs_rest.csv").set_index("quality")
    bm = X.read("class_boundary_models.csv").set_index("boundary")
    cs = X.read("class_shap.csv").set_index("quality")
    pred = cs["mean_prediction"]
    kids += [
        html.H2("What separates the classes (E16, src/class_analysis.py)", className="section"),
        html.P("Pooled statistics mostly describe 5 vs 6 (82% of the wines). Here each class and each boundary "
               "between neighbouring classes is analysed on its own.", className="sub"),
        html.Div(className="kpi-row", children=[
            tile("Class 3 vs all others", f"AUC {ovr.loc[3, 'auc_all']:.2f}", "0.5 = cannot be recognised"),
            tile("Class 4 vs all others", f"AUC {ovr.loc[4, 'auc_all']:.2f}", "0.5 = cannot be recognised"),
            tile("lgbm_reg, class 4 vs 5", f"AUC {bm.loc['4|5', 'auc_global_lgbm_reg']:.2f}",
                 "below 0.5: ranks class 4 above class 5"),
            tile("lgbm_reg, class 7 vs 8", f"AUC {bm.loc['7|8', 'auc_global_lgbm_reg']:.2f}",
                 "below 0.5: ranks class 8 below class 7"),
            tile("Mean prediction by true class", " · ".join(f"{v:.2f}" for v in pred),
                 "classes 3 → 8: not monotone"),
        ]),
        html.Div(className="grid", children=[
            card("Only alcohol moves across classes, and not monotonically",
                 "Mean of each feature per class in SD units of all wines (0 = the average wine; blue = above, red "
                 "= below). Class 5 has the least alcohol, class 8 less than class 7. No other feature reaches "
                 "±0.25 SD in any class.", "g-prof", "t-prof"),
            card("Feature by feature, each boundary is close to a coin flip",
                 "Univariate AUC between two neighbouring classes, on the wines of those two classes only (0.5 = no "
                 "separation; blue = higher in the better class, red = lower; * = 95% interval excludes 0.5).",
                 "g-bnd", "t-bnd"),
            card("At 4|5 and 7|8 the global model ranks the classes the wrong way round",
                 "5-fold CV AUC of a LightGBM trained only on the two classes (bars), and of the global lgbm_reg "
                 "out-of-fold score on the same wines (diamond, 95% CI). A pair model gets 0.63 at 4|5 by using "
                 "alcohol reversed; a single rising score cannot.", "g-bm", "t-bm", wide=True),
            card("Classes 3 and 4 cannot be recognised at all",
                 "Each class against all other wines: 5-fold CV AUC of a LightGBM on all 11 features (whiskers: "
                 "95% CI). Class 8 is found only by its higher alcohol, which it shares with class 7.",
                 "g-ovr", "t-ovr"),
            card("The rare classes have the alcohol of ordinary wines",
                 "Share of each class in each whole-number alcohol band. Class 4 looks like class 6; class 8 has "
                 "fewer 11–12.9% wines than class 7.", "g-bands", "t-bands"),
            card("What lgbm_reg does for each true class",
                 "Mean TreeSHAP contribution among the wines of each class, and how far the prediction would have "
                 "to move from the average (5.65) to reach the true class. The features never push a rare wine "
                 "far from the middle.", "g-cshap", "t-cshap", wide=True),
        ]),
    ]
    return html.Div(kids)


def experiments_layout():
    kids = []
    if X.available("rq"):
        imp, _ = X.importance()
        ag = X.agreement().to_numpy()
        tau = np.median(ag[np.triu_indices_from(ag, 1)])
        tests = X.read("rq_alcohol_tests.csv").set_index("test")
        t13 = tests.loc[">=13 vs 12.0-12.9"]
        pairs = X.read("rq_interactions.csv")
        ranks = pairs.loc[pairs["acid_x_sugar"], "rank"]
        an = X.read("rq_acid_sugar_anova.csv")
        kids += [
            html.H2("E15: three research questions (src/research_questions.py)", className="section"),
            html.Div(className="grid", children=[
                card(f"Q1. Alcohol ranks first on every measure; after it the measures disagree (median Kendall "
                     f"τ {tau:.2f})",
                     "Rank of each feature (1 = most important) under seven importance measures. Rows are sorted "
                     "by mean rank. Total SO2, sulphates and free SO2 follow alcohol on most measures.",
                     "g-rank", "t-rank"),
                card("Q1. Model-based shares agree; score-based losses do not",
                     "Kendall τ between two measures' rankings of the 10 features other than alcohol (1 = same "
                     "order). Each of those features moves QWK by less than the seed noise.", "g-agree", "t-agree"),
                card(f"Q2. Quality stops rising at about 12.5% alcohol; wines at 13% or more score "
                     f"{-t13['diff']:.2f} lower (n = {int(t13['n_a'])}, p = {t13['p']:.3f})",
                     "Blue: mean quality per 0.5% alcohol bin with 95% CI. Orange: what lgbm_reg predicts when "
                     "only alcohol changes (partial dependence). The model learned a smaller drop, smoothed over "
                     "the 43-wine tail.", "g-plateau", "t-plateau", wide=True),
                card(f"Q3. The acidity × sugar pairs rank #{ranks.min()}–#{ranks.max()} of {len(pairs)} "
                     "interactions",
                     "Mean |SHAP interaction value| of lgbm_reg (4,000 wines): the 12 strongest pairs and the four "
                     "acid × sugar pairs (orange). The real interactions involve alcohol.", "g-pairs", "t-pairs2"),
                card(f"Q3. Sugar and acid explain under {an['r2_interaction_pct'].max():.2f}% of quality, even "
                     f"combined (interaction p ≥ {an['p'].min():.2f})",
                     "Share of the variance in quality left after the alcohol band, explained by quintiles of "
                     "residual sugar, of the acid measure, both, or their full 5×5 grid (the interaction).",
                     "g-anova", "t-anova"),
                card("Q3. Allowing acid × sugar interactions gains nothing",
                     "LightGBM with interaction constraints, nested-CV QWK against a fully additive model (dots: 6 "
                     "seeds; line: mean). The sugar/acid ratio's gain is matched by a shuffled copy of the ratio: "
                     "it comes from the extra column, not the chemistry.", "g-cons", "t-cons", wide=True),
            ]),
        ]
    else:
        kids.append(html.Div(missing("rq"), className="grid"))

    if X.available("imbalance"):
        s = X.imbalance_summary()
        base = s.loc["reg"]
        bal = s.loc["clf_balanced_argmax"]
        kids += [
            html.H2("E17: correcting the class imbalance (src/imbalance.py)", className="section"),
            html.Div(className="kpi-row", children=[
                tile("Baseline QWK", f"{base['qwk']:.4f}", "lgbm_reg, mean of 3 seeds"),
                tile("Best rebalanced QWK", f"{s.loc[s['kind'] == 'Reweighting / resampling', 'qwk'].max():.4f}",
                     "√ class weights"),
                tile("Balanced accuracy, baseline", f"{base['balanced_acc']:.3f}",
                     f"best other method {s['balanced_acc'].max():.3f}"),
                tile("Precision of 'quality 3–4' predictions", f"{bal['precision_3_4']:.1%}",
                     "balanced classifier; base rate 3.6% = random"),
            ]),
            html.Div(className="grid", children=[
                card("Every rebalancing method lowers QWK, and none raises balanced accuracy",
                     "Each dot is one method, nested CV, mean of 3 seeds. Up = better QWK, right = better recall "
                     "averaged over the 6 classes. Hover for the rare-class recall.", "g-trade", "t-trade"),
                card("Rare classes are only found by predicting them at random",
                     "Recall per true class (%), seed 42. Only the balanced classifier with the most-likely-class "
                     "rule predicts 3, 4 and 8 in numbers, at a precision equal to their base rate.",
                     "g-recall", "t-recall"),
            ]),
        ]
    else:
        kids.append(html.Div(missing("imbalance"), className="grid"))

    if X.available("losses"):
        ls = X.losses_summary()
        lg = X.read("ordinal_losses_lgbm.csv").groupby("loss")["qwk_cuts"].mean()
        best = ls["qwk_cuts"].idxmax()
        kids += [
            html.H2("E18: ordinal loss functions (src/ordinal_losses.py)", className="section"),
            html.Div(className="kpi-row", children=[
                tile("MLP, MSE", f"{ls.loc['mse', 'qwk_cuts']:.4f}", "mean of 10 seeds"),
                tile(f"MLP, best loss", f"{ls.loc[best, 'qwk_cuts']:.4f}",
                     f"{ls.loc[best, 'name']}; beats MSE on {int(ls.loc[best, 'seeds_better_than_mse'])}/10 seeds"),
                tile("LightGBM, distance-aware NLL", f"{lg['lgbm_sord_1']:.4f}",
                     f"cross-entropy {lg['lgbm_ce']:.4f}: no difference"),
                tile("lgbm_reg (squared error)", f"{LGBM_REG_6:.4f}", "6 seeds: still the best"),
            ]),
            html.Div(className="grid", children=[
                card("Ordinal losses help a neural network a little; none reaches LightGBM",
                     "The same MLP trained with each loss (10 seeds). Blue: with QWK-fitted cut points, as every model "
                     "here is scored. Orange: the loss's own decision (round, most likely class, or CORAL's count). "
                     "The cut points are worth 0.04–0.10; the loss about 0.003.", "g-loss", "t-loss", wide=True),
            ]),
        ]
    else:
        kids.append(html.Div(missing("losses"), className="grid"))

    if X.available("hierarchical"):
        hs = X.read("hierarchical_summary.csv").set_index("model")
        hierarchical = hs.loc["hierarchical"]
        single = hs.loc["single_clf"]
        stage_names = {
            "router_accuracy": "Alcohol-only router: overall accuracy",
            "router_recall_A": "Alcohol-only router: group A recall",
            "router_recall_B": "Alcohol-only router: group B recall",
            "router_recall_C": "Alcohol-only router: group C recall",
            "a_3_vs_4_6_accuracy": "Group A: 3 vs 4 or 6 accuracy",
            "a_3_recall": "Group A: class 3 recall",
            "a_3_precision": "Group A: class 3 precision",
            "a_4_vs_6_accuracy": "Group A: 4 vs 6 accuracy",
            "a_4_recall": "Group A: class 4 recall",
            "a_6_recall": "Group A: class 6 recall",
            "b_7_vs_8_accuracy": "Group B: 7 vs 8 accuracy",
            "b_7_recall": "Group B: class 7 recall",
            "b_8_recall": "Group B: class 8 recall",
        }
        stages = X.read("hierarchical_stages.csv").replace({"stage": stage_names})
        kids += [
            html.H2("E19: alcohol routing with class-specific models (src/hierarchical.py)", className="section"),
            html.Div(className="kpi-row", children=[
                tile("Hierarchical QWK", f"{hierarchical['qwk_mean']:.4f}",
                     f"± {hierarchical['qwk_std']:.4f} across 3 seeds"),
                tile("Single-stage QWK", f"{single['qwk_mean']:.4f}",
                     "all features, LightGBM argmax, same folds"),
                tile("Hierarchical balanced accuracy", f"{hierarchical['balanced_accuracy_mean']:.3f}",
                     f"single-stage {single['balanced_accuracy_mean']:.3f}"),
                tile("Recall, class 3", f"{hierarchical['recall_3_mean']:.1%}",
                     f"single-stage {single['recall_3_mean']:.1%}"),
                tile("Recall, class 8", f"{hierarchical['recall_8_mean']:.1%}",
                     f"single-stage {single['recall_8_mean']:.1%}"),
            ]),
            html.Div(className="grid", children=[
                card("End-to-end recall by true class",
                     "Out-of-fold recall averaged across 3 seeds. Every wine passes through the alcohol-only router "
                     "and then the selected feature-based branch; the comparison model predicts all six classes "
                     "directly from all features.", "g-hier-recall", "t-hier-recall", wide=True),
                card("Stage diagnostics",
                     "Branch accuracy, per-class recall, and class-3 precision are measured on held-out wines "
                     "belonging to each branch. End-to-end recall can be lower because a wrong top-level route "
                     "prevents a branch from correcting it.",
                     body=table_view(stages.rename(columns={
                         "stage": "stage", "mean_value": "mean metric value",
                         "sd_across_seeds": "SD across seeds"
                     }), {"mean metric value": ".3f", "SD across seeds": ".3f"})),
            ]),
        ]
    else:
        kids.append(html.Div(missing("hierarchical"), className="grid"))

    if X.available("hierarchical_sulfur"):
        hs = X.read("hierarchical_sulfur_summary.csv").set_index("model")
        cascade = hs.loc["hierarchical_sulfur"]
        single = hs.loc["single_clf"]
        stage_names = {
            "c_vs_ab_accuracy": "Alcohol-only: C vs A/B accuracy",
            "c_recall": "Alcohol-only: group C recall",
            "c_precision": "Alcohol-only: group C precision",
            "ab_router_accuracy": "Alcohol + total SO2: A vs B accuracy",
            "ab_router_recall_A": "Alcohol + total SO2: group A recall",
            "ab_router_recall_B": "Alcohol + total SO2: group B recall",
            "a_3_vs_4_6_accuracy": "Group A: 3 vs 4 or 6 accuracy",
            "a_3_recall": "Group A: class 3 recall",
            "a_3_precision": "Group A: class 3 precision",
            "a_4_vs_6_accuracy": "Group A: 4 vs 6 accuracy",
            "a_4_recall": "Group A: class 4 recall",
            "a_6_recall": "Group A: class 6 recall",
            "b_7_vs_8_accuracy": "Group B: 7 vs 8 accuracy",
            "b_7_recall": "Group B: class 7 recall",
            "b_8_recall": "Group B: class 8 recall",
        }
        stages = X.read("hierarchical_sulfur_stages.csv").replace({"stage": stage_names})
        kids += [
            html.H2("E20: separate class 5, then route A vs B using total SO2 "
                    "(src/hierarchical_sulfur.py)", className="section"),
            html.Div(className="kpi-row", children=[
                tile("Two-stage router QWK", f"{cascade['qwk_mean']:.4f}",
                     f"± {cascade['qwk_std']:.4f} across 3 seeds"),
                tile("Single-stage QWK", f"{single['qwk_mean']:.4f}",
                     "all features, LightGBM argmax, same folds"),
                tile("Group C recall at stage 1", f"{stages.loc[stages.stage == 'Alcohol-only: group C recall', 'mean_value'].iloc[0]:.1%}",
                     "alcohol-only C vs A/B decision"),
                tile("Group B recall at stage 2", f"{stages.loc[stages.stage == 'Alcohol + total SO2: group B recall', 'mean_value'].iloc[0]:.1%}",
                     "on true A/B wines, before branch models"),
                tile("End-to-end recall, class 8", f"{cascade['recall_8_mean']:.1%}",
                     f"single-stage {single['recall_8_mean']:.1%}"),
            ]),
            html.Div(className="grid", children=[
                card("End-to-end recall by true class",
                     "Out-of-fold recall averaged across 3 seeds. Alcohol first separates C from A/B; wines not "
                     "routed to C are then classified as A or B using alcohol and total sulfur dioxide. The final "
                     "branch classifiers match E19.", "g-hier-sulfur-recall", "t-hier-sulfur-recall", wide=True),
                card("Stage diagnostics",
                     "Stage 2 scores only true A/B wines; branch metrics score held-out wines belonging to that "
                     "branch. End-to-end recall also reflects errors made by earlier routing stages.",
                     body=table_view(stages.rename(columns={
                         "mean_value": "mean metric value", "sd_across_seeds": "SD across seeds"
                     }), {"mean metric value": ".3f", "SD across seeds": ".3f"})),
            ]),
        ]
    else:
        kids.append(html.Div(missing("hierarchical_sulfur"), className="grid"))

    for part, build in (("interactions", e21_section), ("uci", e22_section), ("thresholds", e23_section),
                        ("specialist", e24_section), ("class5", e25_section), ("tree", e26_section),
                        ("face", e27_section), ("noalc", e28_section)):
        kids += build() if X.available(part) else [html.Div(missing(part), className="grid")]
    return html.Div(kids)


def e27_section():
    s = X.read("mlp_face_summary.csv")
    bag = s[s["model"].str.startswith("mean")].set_index("variant")
    ref = s[s["variant"] == "reference"].iloc[0]
    imp = X.read("mlp_face_importance.csv").set_index("feature")
    local = X.read("mlp_face_local.csv")
    best = imp["variant"].iloc[0]
    others = imp.drop("alcohol")
    max_other = max(abs(sum(r[f"face: {f}"] for f in FEATURES if f != "alcohol")) for _, r in local.iterrows())
    return [
        html.H2("E27: a Keras MLP explained exactly with FACE (src/mlp_face.py)", className="section"),
        html.P("FACE (Carles-Bou & Carmona, Neural Networks 2026; github.com/CarlesBou/mlpxai) explains one prediction "
               "of a ReLU network at a time. Around any wine the network is exactly linear, so its output splits into "
               "an intercept plus one contribution per feature, measured in quality points relative to an average "
               "wine. The parts add up to the output exactly; SHAP and LIME only approximate this.", className="sub"),
        html.Div(className="kpi-row", children=[
            tile("Wide MLP (64-64 + steps)", f"{bag.loc['wide', 'qwk_mean']:.4f}",
                 f"{bag.loc['wide', 'vs_lgbm_reg']:+.4f} vs lgbm_reg ({ref['qwk_mean']:.4f}), same folds"),
            tile("Repository MLP (30-20-5)", f"{bag.loc['repo', 'qwk_mean']:.4f}",
                 f"{int(bag.loc['repo', 'collapsed_fits_refitted'])} of 15 fits died and were refitted"),
            tile("FACE fidelity", "exact", "contributions sum to the output within 1e-6"),
            tile("Alcohol's share of attribution", f"{imp.loc['alcohol', 'face_share_pct']:.0f}%",
                 f"TreeSHAP on lgbm_reg {imp.loc['alcohol', 'shap_share_pct_lgbm_reg']:.0f}%"),
            tile("All other features together", f"≤ {max_other:.2f}",
                 "quality points, in the explained example wines"),
        ]),
        html.Div(className="grid", children=[
            card("The network learned the alcohol staircase",
                 f"FACE contribution of alcohol (its own input plus the three step inputs) for 3,000 training wines, "
                 f"{X.FACE_VARIANTS[best].lower()} fitted on all of train. Flat within each band, jumps at 10, 11 and "
                 "12%: the same steps as the tree, the EBM and the alcohol-step analysis.",
                 "g-e27-alc", "t-e27-alc", wide=True),
            card("Three class-6 wines, three different predictions, all because of alcohol",
                 "The most typical wine predicted 5, 6 and 7 (all three are truly class 6). Bars = FACE contribution "
                 "of each feature; blue raises the predicted quality, red lowers it. The title is the exact sum: "
                 "network output = intercept + contributions.", "g-e27-local", "t-e27-local", wide=True),
            card(f"FACE and SHAP agree only on alcohol; the other features get {others['face_share_pct'].min():.0f}–"
                 f"{others['face_share_pct'].max():.0f}% each",
                 "Share of total mean |attribution|: FACE on the MLP vs TreeSHAP on lgbm_reg. Below alcohol the two "
                 "orders differ, as every importance measure did in E15.", "g-e27-imp", "t-e27-imp"),
            card("Accuracy: the explained network is a little behind LightGBM",
                 "Nested-CV QWK per seed (3 seeds, same folds as the leaderboard); the tiles show the network whose "
                 "score is the average of the 3 seeds' outputs, which scores higher. The repository's 30-20-5 network "
                 "has a 5-unit layer that often dies (constant output); dead fits were refitted with a new seed.",
                 "g-e27-qwk", "t-e27-qwk"),
            card("Where each true class ends up (wide MLP)",
                 "Nested-CV predictions, mean of 3 seeds. Like every model here it never gets classes 3 and 4 and "
                 "predicts 46% of class 6 as 5.", "g-e27-cm", "t-e27-cm"),
        ]),
    ]


def e28_section():
    s = X.read("mlp_no_alcohol_summary.csv").set_index("model")
    bag = s.loc["MLP without alcohol, mean of 3 seeds"]
    lgb0 = s.loc["LightGBM without alcohol (E13)", "qwk_mean"]
    e27 = s.loc["MLP with alcohol (E27 wide)", "qwk_mean"]
    imp = X.read("mlp_no_alcohol_importance.csv").set_index("feature")
    top = imp.index[0]
    ratio = imp.loc[top, "face_mean_abs"] / imp.loc[top, "face_mean_abs_with_alcohol_e27"]
    return [
        html.H2("E28: the same MLP without alcohol (src/mlp_no_alcohol.py)", className="section"),
        html.P("The E27 wide network (64-64 ReLU) trained on the ten other features only, with no alcohol and no "
               "alcohol steps. Same folds and nested-CV scoring; FACE shows what the network uses instead.",
               className="sub"),
        html.Div(className="kpi-row", children=[
            tile("MLP without alcohol", f"{bag['qwk_mean']:.4f}", f"{e27:.4f} with alcohol (E27)"),
            tile("LightGBM without alcohol", f"{lgb0:.4f}", "E13, same outer folds"),
            tile("Score vs alcohol (Spearman)", f"{bag['spearman_with_alcohol']:.2f}",
                 "alcohol is never an input: a proxy rebuilt from other features"),
            tile("Score vs quality (Spearman)", f"{bag['spearman_with_quality']:.2f}",
                 f"lgbm_reg {s.loc['lgbm_reg, all 11 features', 'spearman_with_quality']:.2f}"),
            tile(f"Top feature: {top}", f"{imp.loc[top, 'face_share_pct']:.0f}%",
                 f"of FACE attribution, {ratio:.1f}x its weight in the E27 network"),
        ]),
        html.Div(className="grid", children=[
            card(f"Without alcohol the network turns to {top}",
                 "FACE mean |contribution| per feature (quality points), for the network without alcohol and for "
                 "the E27 network that sees alcohol. Every feature gains weight, sulfur dioxide most.",
                 "g-e28-imp", "t-e28-imp"),
            card("QWK falls to under a third of the full model's",
                 "Nested-CV QWK per seed; the dashed line is LightGBM without alcohol (E13). The tile shows the "
                 "network whose score is the average of the 3 seeds' outputs; the tick here is the mean of the "
                 "per-seed QWKs. The table adds the E27 network and lgbm_reg on all features.",
                 "g-e28-qwk", "t-e28-qwk"),
            card("Where each true class ends up",
                 "Nested-CV predictions, mean of 3 seeds. The predictions are close to unordered: class 5 is "
                 "predicted 6 more often than 5.", "g-e28-cm", "t-e28-cm"),
        ]),
    ]


def e21_section():
    s = X.read("alcohol_interactions_summary.csv")
    inter = s[s["variant"] == "interaction"].set_index("pair")
    r = X.read("alcohol_interactions.csv")
    additive = r[r["variant"] == "additive"].groupby("pair")["qwk"].mean()
    noise = additive.max() - additive.min()
    n_seeds = r["seed"].nunique()
    tiles = [tile(f"alcohol × {X.PAIR_NAMES[p]} vs additive", f"{inter.loc[p, 'vs_additive_mean']:+.4f}",
                  f"better on {int(inter.loc[p, 'seeds_improved_vs_additive'])}/{n_seeds} seeds; "
                  f"vs shuffled control {inter.loc[p, 'interaction_minus_shuffled_mean']:+.4f}")
             for p in inter.index]
    tiles.append(tile("Gap between the two additive baselines", f"{noise:.4f}",
                      "nearly the same model run twice: the noise floor"))
    return [
        html.H2("E21: focused alcohol interaction tests (src/alcohol_interactions.py)", className="section"),
        html.Div(tiles, className="kpi-row"),
        html.Div(className="grid", children=[
            card("Neither alcohol interaction beats the additive model",
                 f"Nested-CV QWK change against the matching fully additive LightGBM ({n_seeds} seeds). 'Shuffled "
                 "control' allows the same interaction with the partner's pair-copy permuted, so it keeps the extra "
                 f"column but not the chemistry. Every effect is smaller than the {noise:.4f} gap between the two "
                 "additive baselines.", "g-e21", "t-e21", wide=True),
        ]),
    ]


def e22_section():
    summ = X.read("original_vs_competition_summary.csv").set_index("dataset")
    q = X.read("original_vs_competition_quality.csv")
    f = X.read("original_vs_competition_features.csv")
    rho = X.read("original_vs_competition_quality_correlations.csv").set_index("feature")
    fc = X.read("original_vs_competition_feature_correlations.csv")
    share_gap = (q["competition_train_share"] - q["uci_red_share"]).abs().max()
    va = rho.loc["volatile acidity"]
    quality_table = q.assign(
        uci=[f"{c:,} ({s:.2%})" for c, s in zip(q["uci_red_count"], q["uci_red_share"])],
        comp=[f"{c:,} ({s:.2%})" for c, s in zip(q["competition_train_count"], q["competition_train_share"])],
    )[["quality", "uci", "comp"]].rename(columns={"uci": "UCI red", "comp": "competition train"})
    pairs = fc.head(8).assign(pair=lambda d: d["feature_a"] + " – " + d["feature_b"])[
        ["pair", "uci_pearson", "competition_pearson", "competition_minus_uci"]].rename(columns={
            "uci_pearson": "UCI r", "competition_pearson": "competition r", "competition_minus_uci": "change"})
    return [
        html.H2("E22: original UCI red wine vs competition data (src/compare_original_data.py)",
                className="section"),
        html.Div(className="kpi-row", children=[
            tile("Rows", f"{summ.loc['Competition train', 'rows']:,} vs {summ.loc['UCI red', 'rows']:,}",
                 "competition train vs UCI red"),
            tile("Exact UCI rows reused",
                 f"{summ.loc['Competition train', 'exact_unique_feature_vectors_shared_with_uci']:,}",
                 "11-feature vectors shared with UCI"),
            tile("Largest class-share gap", f"{100 * share_gap:.2f} pp", "the quality balance is nearly identical"),
            tile("Volatile acidity vs quality", f"{va['uci_spearman_with_quality']:+.2f} → "
                 f"{va['competition_spearman_with_quality']:+.2f}", "Spearman, UCI → competition"),
            tile("Train vs test, largest KS", f"{f['competition_train_test_ks_statistic'].max():.3f}",
                 "competition train and test match"),
        ]),
        html.Div(className="grid", children=[
            card("The synthetic data kept alcohol's link to quality and lost most of the others",
                 "Spearman correlation of each feature with quality, UCI red wine vs competition train.",
                 "g-e22-rho", "t-e22-rho"),
            card("Competition features are narrower than UCI, but less so once the tails are ignored",
                 "Competition train spread as a ratio of the UCI spread (1 = same). The SD ratio is pulled down by "
                 "UCI's outlying values (chlorides, residual sugar); the interquartile-range ratio ignores the tails.",
                 "g-e22-spread", "t-e22-spread"),
            card("The quality classes have almost the same shares", "Wines per class (share of the dataset).",
                 body=table_view(quality_table)),
            card("Feature–feature correlations also weakened",
                 "The 8 feature pairs whose Pearson correlation changed most.",
                 body=table_view(pairs, {"UCI r": "+.3f", "competition r": "+.3f", "change": "+.3f"})),
        ]),
    ]


def e23_section():
    s = X.read("hierarchical_thresholds_summary.csv").set_index("method")
    g = s.loc["global_thresholds"]
    n_seeds = X.read("hierarchical_thresholds.csv")["seed"].nunique()
    tiles = [tile("Global cut points", f"{g['qwk_mean']:.4f}", f"± {g['qwk_sd_across_seeds']:.4f} across "
                  f"{n_seeds} seeds")]
    for m in ("E19_router_thresholds", "E20_router_thresholds"):
        tiles.append(tile(X.THRESHOLD_NAMES[m].split(" + ")[0], f"{s.loc[m, 'vs_global_qwk_mean']:+.4f}",
                          f"vs global; better on {int(s.loc[m, 'seeds_improved_vs_global'])}/{n_seeds} seeds, "
                          f"{int(s.loc[m, 'folds_improved_vs_global'])}/{5 * n_seeds} folds"))
    tiles.append(tile("Recall, class 7", f"{g['recall_7_mean']:.1%}",
                      f"routed: {s.loc['E19_router_thresholds', 'recall_7_mean']:.1%} / "
                      f"{s.loc['E20_router_thresholds', 'recall_7_mean']:.1%}"))
    return [
        html.H2("E23: one score, router-specific cut points (src/hierarchical_thresholds.py)", className="section"),
        html.Div(tiles, className="kpi-row"),
        html.Div(className="grid", children=[
            card("Routing before the cut points costs about 0.045 QWK",
                 "The same all-feature LightGBM regression score in every row. Global: one set of QWK cut points. "
                 "Routed: the E19 / E20 router picks a group (A = 3, 4, 6; B = 7, 8; C = 5) and group-specific cut "
                 "points assign a class inside it. All cut points are fitted on inner out-of-fold scores.",
                 "g-e23", "t-e23"),
            card("The routers suppress classes 7 and 8 instead of recovering them",
                 "Out-of-fold recall per true class, mean over seeds.", "g-e23-recall", "t-e23-recall"),
        ]),
    ]


def e24_section():
    s = X.read("specialist_56_summary.csv").set_index("method")
    g, sp = s.loc["global_classifier"], s.loc["specialist_override"]
    n_seeds = X.read("specialist_56.csv")["seed"].nunique()
    return [
        html.H2("E24: class-5/6 specialist after the six-class model (src/specialist_56.py)", className="section"),
        html.Div(className="kpi-row", children=[
            tile("Six-class LightGBM", f"{g['qwk_mean']:.4f}", "most likely class, no cut points"),
            tile("+ 5/6 specialist", f"{sp['qwk_mean']:.4f}",
                 f"{sp['vs_global_qwk_mean']:+.4f}; better on {int(sp['seeds_improved_vs_global'])}/{n_seeds} seeds, "
                 f"{int(sp['folds_improved_vs_global'])}/{5 * n_seeds} folds"),
            tile("Wines sent to the specialist", f"{sp['route_coverage_mean']:.1%}", "global model said 5 or 6"),
            tile("Predictions it changes", f"{sp['specialist_change_rate_on_routed_mean']:.2%}",
                 "of the wines it receives"),
            tile("Recall 3 / 4 / 8", f"{sp['recall_3_mean']:.0%} / {sp['recall_4_mean']:.0%} / "
                 f"{sp['recall_8_mean']:.0%}", "unchanged"),
        ]),
        html.Div(className="grid", children=[
            card("A consistent but tiny gain",
                 f"QWK per seed ({n_seeds} seeds sharing the same five folds, so the seeds are not independent "
                 "replications). The specialist is a LightGBM trained only on classes 5 and 6 and replaces the "
                 "global model's 5/6 predictions. It changes so few predictions that the gain stays near +0.001.",
                 "g-e24", "t-e24", wide=True),
        ]),
    ]


def e25_section():
    s = X.read("class5_vs_rest_summary.csv").iloc[0]
    return [
        html.H2("E25: class 5 versus all other classes (src/class5_vs_rest.py)", className="section"),
        html.Div(className="kpi-row", children=[
            tile("ROC AUC", f"{s['roc_auc']:.3f}", "out-of-fold, 5 folds"),
            tile("Class-5 recall", f"{s['class5_recall']:.1%}", f"at a fixed {s['threshold']:.1f} cutoff"),
            tile("Class-5 precision", f"{s['class5_precision']:.1%}", "base rate 42%"),
            tile("F1", f"{s['class5_f1']:.3f}", f"accuracy {s['accuracy']:.1%}"),
        ]),
        html.Div(className="grid", children=[
            card("Class 5 is found, but half of classes 4 and 6 are labelled 5 as well",
                 "Share of each true class that the binary LightGBM labels 'quality 5' (blue). A detection "
                 "experiment, not a six-class predictor; the 0.5 cutoff was not tuned.", "g-e25", "t-e25", wide=True),
        ]),
    ]


def e26_section():
    import base64
    s = X.read("single_tree_regressor_summary.csv").iloc[0]
    leaves = X.read("single_tree_regressor_leaves.csv")
    cv = X.read("single_tree_regressor_cv.csv")
    lb = X.TREE_PUBLIC_LB
    counts, labels = X.tree_confusion()
    recall = np.diag(counts) / counts.sum(1)
    img = None
    if X.TREE_FIGURE.exists():
        img = html.Img(src="data:image/png;base64," + base64.b64encode(X.TREE_FIGURE.read_bytes()).decode(),
                       alt="The single decision tree: alcohol splits at 9.97, 10.95 and 11.95, then one split on "
                           "sulphates, fixed acidity or pH; each leaf shows its wines, mean quality and class.",
                       style={"width": "100%", "height": "auto"})
    worst = cv.loc[cv["qwk_delta_tree_minus_lgbm"].idxmin()]
    return [
        html.H2("E26: a single decision-tree regressor (src/single_tree_regressor.py)", className="section"),
        html.Div(className="kpi-row", children=[
            tile("Tree, nested-CV QWK", f"{s['tree_nested_qwk_mean']:.4f}", f"± {s['tree_nested_qwk_sd']:.4f} over "
                 "5 folds"),
            tile("LightGBM, same folds", f"{s['lgbm_nested_qwk_mean']:.4f}",
                 f"tree {s['paired_qwk_delta_mean']:+.4f}; wins {int(s['tree_folds_won'])}/5 folds"),
            tile("Public LB", f"{lb['single decision tree']:.4f}",
                 f"lgbm_reg {lb['lgbm_reg']:.4f} · nnls {lb['nnls ensemble']:.4f} (noise ± 0.01)"),
            tile("Tree size", f"{len(leaves)} leaves", f"depth {int(leaves['final_depth'].iloc[0])}; "
                 f"{leaves['predicted_class'].nunique()} distinct classes"),
            tile("Recall, class 3 / 4", f"{recall[0]:.0%} / {recall[1]:.1%}",
                 f"lowest leaf mean {leaves['mean_quality'].min():.2f}: above the 4|5 cut point"),
        ]),
        html.Div(className="grid", children=[
            card("The whole model: three alcohol splits and one adjustment per band",
                 "The final tree, fitted on all 15,000 wines. Value = mean quality of the wines in the node; each "
                 "leaf's class comes from the QWK cut points. Below: the same tree as one rule per leaf.",
                 body=html.Div([img, table_view(
                     leaves[["leaf", "rule", "wines", "predicted_class", "mean_quality"]].rename(columns={
                         "rule": "rule (all conditions hold)", "predicted_class": "predicted class",
                         "mean_quality": "mean quality"}), {"wines": ",", "mean quality": ".2f"})]),
                 wide=True),
            card("Where each true class ends up",
                 "Nested-CV predictions for the 15,000 training wines. The tree never predicts 3; classes 3, 4 "
                 "and 8 are spread over 5, 6 and 7, and 46% of class 6 is predicted 5.", "g-e26-cm", "t-e26-cm"),
            card(f"Most of the gap to LightGBM is one fold (fold {int(worst['fold'])}: "
                 f"{worst['tree_outer_qwk']:.3f} vs {worst['lgbm_outer_qwk']:.3f})",
                 "Outer-fold QWK of the tuned tree and of LightGBM on the same folds and cut-point procedure. On the "
                 "other folds the tree is within 0.01 of LightGBM.", "g-e26-folds", "t-e26-folds"),
        ]),
    ]


app = Dash(__name__, title="Wine quality EDA")
app.layout = html.Div(className="app", children=[
    dcc.Location(id="url", refresh=False),
    dcc.Store(id="theme-sink"),
    html.Div(className="header", children=[
        html.Div([
            html.H1("Wine quality: exploratory data analysis"),
            html.P("HW3 Kaggle data (nycu-big-data-2026-fall-assignment-3): 11 physicochemical measurements of "
                   "synthetic red wines, generated from the UCI red-wine data, with a quality score from 3 to 8.",
                   className="sub"),
        ]),
        control("Theme", dcc.RadioItems([{"label": "Light", "value": "light"}, {"label": "Dark", "value": "dark"}],
                                        "light", id="theme", inline=True)),
    ]),
    html.Div(className="kpi-row", children=[
        tile("Train wines", f"{K['train']:,}", "with quality labels"),
        tile("Test wines", f"{K['test']:,}", "to predict"),
        tile("Features", str(K["features"]), "all numeric"),
        tile("Quality classes", K["classes"], "ordinal"),
        tile("Mean quality", f"{K['mean_quality']:.2f}", "train"),
        tile("Missing values", f"{K['missing']:,}", "train + test"),
    ]),
    dcc.Tabs(id="tabs", value="findings", className="tabs", children=[
        tab("Findings", "findings", findings_tab),
        tab("Overview", "overview", overview_tab),
        tab("Feature explorer", "explorer", explorer_tab),
        tab("Correlations", "correlations", correlations_tab),
        tab("Alcohol steps", "alcohol", alcohol_tab),
        tab("Data quality and drift", "quality", quality_tab),
        tab("By class", "classes", classes_layout()),
        tab("Models: why the score", "models", models_layout()),
        tab("Experiments", "experiments", experiments_layout()),
    ]),
])

# The theme switch sets data-theme on <html>, which swaps the CSS variables (page, cards, tables, Dash controls).
app.clientside_callback(
    "function(theme) { document.documentElement.setAttribute('data-theme', theme); return theme; }",
    Output("theme-sink", "data"), Input("theme", "value"))


# ------------------------------------------------------------------------------------------------ callbacks
TABS = ("findings", "overview", "explorer", "correlations", "alcohol", "quality", "classes", "models",
        "experiments")


@app.callback(Output("tabs", "value"), Output("theme", "value"), Input("url", "search"))
def from_url(search):
    """Open a tab / theme from the URL, e.g. http://127.0.0.1:8050/?tab=alcohol&theme=dark"""
    q = parse_qs((search or "").lstrip("?"))
    tab_ = q.get("tab", ["findings"])[0]
    theme = q.get("theme", ["light"])[0]
    return (tab_ if tab_ in TABS else "findings"), (theme if theme in charts.THEMES else "light")


@app.callback(Output("g-class", "figure"), Output("t-class", "children"),
              Output("g-tcorr", "figure"), Output("t-tcorr", "children"),
              Input("theme", "value"))
def update_overview(theme):
    t = charts.THEMES[theme]
    tc = eda.target_correlation("spearman")
    return (charts.class_counts(COUNTS, t),
            table_view(COUNTS.rename(columns={"share": "share of train"}), {"wines": ",", "share of train": ".1%"}),
            charts.target_correlation(tc, t, "spearman"),
            table_view(tc.iloc[::-1].rename(columns={"r": "Spearman ρ", "lo": "95% CI low", "hi": "95% CI high"}),
                       {"Spearman ρ": "+.3f", "95% CI low": "+.3f", "95% CI high": "+.3f"}))


@app.callback(Output("g-density", "figure"), Output("t-density", "children"), Output("s-density", "children"),
              Output("g-box", "figure"), Output("t-box", "children"),
              Output("g-binned", "figure"), Output("t-binned", "children"), Output("s-binned", "children"),
              Output("g-comp", "figure"), Output("t-comp", "children"),
              Input("feature", "value"), Input("bins", "value"), Input("range", "value"), Input("theme", "value"))
def update_explorer(feature, bins, rng, theme):
    t = charts.THEMES[theme]
    clip = rng == "clip"
    train, _ = eda.frames()

    dens = eda.density(feature, bins, clip)
    width = dens["right"].iloc[0] - dens["left"].iloc[0]
    s_density = (f"Share of wines in each {width:.6g}-wide bin, train (blue) vs test (orange). {feature} takes "
                 f"{train[feature].nunique()} distinct values on a {eda.grid_step(train[feature]):g} grid; "
                 f"skew {train[feature].skew():.2f}.")
    t_density = table_view(pd.DataFrame({"bin": [span(a, b) for a, b in zip(dens["left"], dens["right"])],
                                         "train %": dens["train_pct"], "test %": dens["test_pct"]}),
                           {"train %": ".2f", "test %": ".2f"})

    cs = eda.class_stats(feature)
    yrange = None
    if clip:
        lo, hi = train[feature].quantile([0.01, 0.99])
        pad = (hi - lo) * 0.05
        yrange = [lo - pad, hi + pad]
    t_box = table_view(cs.rename(columns={"lowerfence": "lower whisker", "upperfence": "upper whisker"}),
                       {"wines": ",", "mean": ".4g", "q1": ".4g", "median": ".4g", "q3": ".4g",
                        "lower whisker": ".4g", "upper whisker": ".4g"})

    b, outside = eda.binned_quality(feature, bins, clip)
    dropped = int((~b["enough"]).sum())
    s_binned = (f"Mean quality of the wines in each bin, with its 95% interval; the grey bars below count the "
                f"wines per bin. {dropped} bin(s) with under {eda.MIN_BIN} wines are not plotted"
                + (f"; {outside:,} wines outside the 1st–99th percentile are left out." if clip and outside
                   else "."))
    t_binned = table_view(pd.DataFrame({"bin": [span(a, c) for a, c in zip(b["left"], b["right"])],
                                        "wines": b["wines"], "mean quality": b["mean"],
                                        "95% CI": [f"{a:.2f}–{c:.2f}" for a, c in zip(b["lo"], b["hi"])],
                                        "plotted": np.where(b["enough"], "yes", "no (too few)")}),
                          {"wines": ",", "mean quality": ".2f"})
    t_comp = table_view(pd.DataFrame({"bin": [span(a, c) for a, c in zip(b["left"], b["right"])],
                                      "wines": b["wines"], **{f"quality {g}": b[g] for g in eda.GROUPS}})
                        [b["enough"].to_numpy()],
                        {"wines": ",", **{f"quality {g}": ".1%" for g in eda.GROUPS}})

    overall = float(train[TARGET].mean())
    return (charts.density(dens, feature, t), t_density, s_density,
            charts.by_class(cs, feature, t, yrange), t_box,
            charts.binned_quality(b, feature, overall, t), t_binned, s_binned,
            charts.composition(b, feature, t), t_comp)


@app.callback(Output("g-corr", "figure"), Output("t-corr", "children"),
              Output("g-biv", "figure"), Output("t-biv", "children"), Output("s-biv", "children"),
              Output("t-pairs", "children"),
              Input("method", "value"), Input("fx", "value"), Input("fy", "value"), Input("bins2d", "value"),
              Input("theme", "value"))
def update_correlations(method, fx, fy, bins2d, theme):
    t = charts.THEMES[theme]
    m = eda.correlation_matrix(method)
    t_corr = table_view(m.reset_index().rename(columns={"index": ""}), {c: "+.3f" for c in m.columns})

    g = eda.bivariate(fx, fy, bins2d, True)
    s_biv = (f"Mean quality of the wines in each cell of {fx} × {fy} (1st–99th percentile of each). Blue: "
             f"above the overall mean of {g['overall']:.2f}, red: below. Cells with under {eda.MIN_CELL} wines "
             f"are blank; the coloured cells hold {g['shown']:,} of {g['total']:,} wines.")
    yy, xx = np.nonzero(g["count"] >= eda.MIN_CELL)
    t_biv = table_view(pd.DataFrame({
        fx: [span(g["ex"][i], g["ex"][i + 1]) for i in xx], fy: [span(g["ey"][j], g["ey"][j + 1]) for j in yy],
        "wines": g["count"][yy, xx], "mean quality": g["mean"][yy, xx]}), {"wines": ",", "mean quality": ".2f"})

    pairs = eda.top_pairs(method)
    return (charts.correlation_heatmap(m, t, method), t_corr,
            charts.bivariate(g, fx, fy, t), t_biv, s_biv,
            table_view(pairs.rename(columns={"r": f"{method.capitalize()} r"}), {f"{method.capitalize()} r": "+.3f"}))


@app.callback(Output("g-alc", "figure"), Output("t-alc", "children"),
              Output("g-jumps", "figure"), Output("t-jumps", "children"),
              Input("theme", "value"))
def update_alcohol(theme):
    t = charts.THEMES[theme]
    prof, bands = eda.alcohol_profile(), eda.alcohol_bands()
    t_alc = table_view(prof.assign(plotted=np.where(prof["enough"], "yes", "no (too few)"))
                       .drop(columns="enough").rename(columns={"alcohol": "alcohol (%)", "mean": "mean quality",
                                                               "lo": "95% CI low", "hi": "95% CI high"}),
                       {"alcohol (%)": "g", "wines": ",", "mean quality": ".2f", "95% CI low": ".2f",
                        "95% CI high": ".2f"})
    j = JUMPS.copy()
    t_jumps = table_view(pd.DataFrame({
        "threshold": [f"{v:g}%" for v in j["threshold"]], "kind": np.where(j["whole"], "whole", "half (control)"),
        "mean just below": j["below_mean"], "mean just above": j["above_mean"], "jump": j["jump"],
        "95% CI": [f"{a:+.2f} to {c:+.2f}" for a, c in zip(j["lo"], j["hi"])],
        "wines below": j["wines_below"], "wines above": j["wines_above"]}),
        {"mean just below": ".2f", "mean just above": ".2f", "jump": "+.2f", "wines below": ",", "wines above": ","})
    return charts.alcohol_profile(prof, bands, t), t_alc, charts.alcohol_jumps(j, t), t_jumps


@app.callback(Output("g-ks", "figure"), Output("t-ks", "children"),
              Output("g-multi", "figure"), Output("t-multi", "children"),
              Input("theme", "value"))
def update_quality(theme):
    t = charts.THEMES[theme]
    t_ks = table_view(DRIFT.iloc[::-1].rename(columns={"ks": "KS statistic", "p": "p-value",
                                                       "train_mean": "train mean", "test_mean": "test mean",
                                                       "smd": "difference (SD)"}),
                      {"KS statistic": ".4f", "p-value": ".3f", "train mean": ".4g", "test mean": ".4g",
                       "difference (SD)": "+.3f"})
    train, test = eda.frames()
    q = pd.DataFrame({"feature": FEATURES,
                      **{f"train {p}": [train[f].quantile(v) for f in FEATURES]
                         for p, v in (("25%", 0.25), ("median", 0.5), ("75%", 0.75))},
                      **{f"test {p}": [test[f].quantile(v) for f in FEATURES]
                         for p, v in (("25%", 0.25), ("median", 0.5), ("75%", 0.75))}})
    t_multi = table_view(q, {c: ".4g" for c in q.columns if c != "feature"})
    return charts.ks(DRIFT, CRIT, t), t_ks, charts.small_multiples(eda.all_densities(), t), t_multi


@app.callback(Output("g-lb", "figure"), Output("t-lb", "children"),
              Output("g-perm", "figure"), Output("t-perm", "children"),
              Output("g-zoom", "figure"), Output("t-zoom", "children"),
              Output("g-fwd", "figure"), Output("t-fwd", "children"),
              Output("g-var", "figure"), Output("t-var", "children"),
              Input("theme", "value"))
def update_models(theme):
    t = charts.THEMES[theme]
    lb, d, f, v, c = M.leaderboard(), M.drivers(), M.forward(), M.variants(), M.ceiling()
    seed_mean, seed_sd = float(np.mean(c["seed_qwk"])), float(np.std(c["seed_qwk"]))
    band = v.set_index("variant").loc["alcohol band only (whole-number part)", "qwk"]
    t_lb = table_view(lb.iloc[::-1][["label", "family", "qwk_mean", "qwk_std", "nll", "public_lb"]].rename(columns={
        "label": "model", "qwk_mean": "nested-CV QWK", "qwk_std": "SD over folds", "nll": "NLL (probabilistic)",
        "public_lb": "public LB"}), {"nested-CV QWK": ".4f", "SD over folds": ".4f", "NLL (probabilistic)": ".4f",
                                      "public LB": ".4f"})
    drv = d[["feature", "perm_loss", "perm_loss_sd", "drop_loss", "drop_loss_sd", "drop_folds_hurt", "qwk_alone",
             "shap_share_pct"]].rename(columns={
        "perm_loss": "loss when shuffled", "perm_loss_sd": "± SD", "drop_loss": "loss when left out",
        "drop_loss_sd": "± SD ", "drop_folds_hurt": "folds hurt (of 5)", "qwk_alone": "QWK alone",
        "shap_share_pct": "SHAP share %"})
    fmt = {"loss when shuffled": "+.4f", "± SD": ".4f", "loss when left out": "+.4f", "± SD ": ".4f",
           "QWK alone": ".4f", "SHAP share %": ".1f"}
    t_fwd = table_view(f.rename(columns={"added": "feature added", "qwk": "nested-CV QWK", "qwk_sd": "SD over folds",
                                         "gain": "change", "gain_sd": "change SD", "gap_to_full": "gap to full"}),
                       {"nested-CV QWK": ".4f", "SD over folds": ".4f", "change": "+.4f", "change SD": ".4f",
                        "gap to full": "+.4f"})
    t_var = table_view(v.rename(columns={"qwk": "nested-CV QWK", "qwk_sd": "SD over folds", "vs_full": "vs full",
                                         "vs_full_sd": "paired SD", "n_features": "features"}),
                       {"nested-CV QWK": ".4f", "SD over folds": ".4f", "vs full": "+.4f", "paired SD": ".4f"})
    return (charts.leaderboard(lb, t, M.FAMILIES, band), t_lb,
            charts.driver_bars(d, t), table_view(drv, fmt),
            charts.driver_zoom(d, seed_sd, t), table_view(drv[drv["feature"] != "alcohol"], fmt),
            charts.forward(f, c["full_lgbm_reg_qwk"], seed_mean, t), t_fwd,
            charts.variants(v, t), t_var)


@app.callback(Output("model-tiles", "children"),
              Output("g-sbc", "figure"), Output("t-sbc", "children"), Output("s-sbc", "children"),
              Output("g-cm", "figure"), Output("t-cm", "children"),
              Output("g-shares", "figure"), Output("t-shares", "children"), Output("s-shares", "children"),
              Input("model", "value"), Input("theme", "value"))
def update_error_analysis(model, theme):
    t = charts.THEMES[theme]
    e = M.error_analysis(model)
    b = e["by_class"]
    never = [str(c) for c, n in zip(b["quality"], b["predicted"]) if n == 0]
    tiles = [
        tile("Nested-CV QWK (pooled)", f"{e['qwk']:.4f}", M.label(model)),
        tile("Exact accuracy", f"{e['accuracy']:.1%}", "predicted class = true class"),
        tile("Within one class", f"{e['within_one']:.1%}", "off by at most 1"),
        tile("Score range", f"{e['score_range'][0]:.2f}–{e['score_range'][1]:.2f}",
             "1st–99th percentile, on a 3–8 scale"),
        tile("Classes never predicted", ", ".join(never) if never else "none", "no wine gets these"),
    ]
    rare = b[b["quality"].isin([3, 4, 8])]
    s_sbc = ("The model's continuous score for the wines of each true class (box = middle 50%, whiskers = 5th–95th "
             "percentile, dashed line in the box = mean). Dashed horizontal lines are the cut points (mean of the 5 "
             f"nested fits). Class 3 averages {b.loc[0, 'mean_score']:.2f} and class 5 {b.loc[2, 'mean_score']:.2f}: "
             "where the boxes overlap, no cut point can separate the classes.")
    s_shares = (f"Classes 3, 4 and 8 are {rare['share_wines'].sum():.1%} of the wines but cause "
                f"{rare['share_penalty'].sum():.1%} of the QWK penalty (the squared-distance-weighted disagreement in "
                "the QWK formula). Orange shows how often the model predicts each class.")
    t_sbc = table_view(b[["quality", "wines", "mean_score", "p05", "q1", "median", "q3", "p95"]].rename(columns={
        "mean_score": "mean score", "p05": "5%", "q1": "25%", "q3": "75%", "p95": "95%"}),
        {"wines": ",", "mean score": ".3f", "5%": ".3f", "25%": ".3f", "median": ".3f", "75%": ".3f", "95%": ".3f"})
    cm = pd.DataFrame(e["confusion"], columns=[f"pred {c}" for c in b["quality"]])
    cm.insert(0, "true class", b["quality"])
    t_cm = table_view(cm, {c: "," for c in cm.columns[1:]})
    t_shares = table_view(b[["quality", "wines", "predicted", "share_wines", "share_predicted", "share_penalty",
                             "recall", "within_one"]].rename(columns={
        "share_wines": "share of wines", "share_predicted": "share of predictions", "share_penalty": "share of penalty",
        "within_one": "within one class"}),
        {"wines": ",", "predicted": ",", "share of wines": ".1%", "share of predictions": ".1%",
         "share of penalty": ".1%", "recall": ".1%", "within one class": ".1%"})
    return (tiles, charts.score_by_class(e, t), t_sbc, s_sbc, charts.confusion(e, t), t_cm,
            charts.class_shares(e, t), t_shares, s_shares)


@app.callback(Output("g-cdens", "figure"), Output("t-cdens", "children"), Output("h-cdens", "children"),
              Output("g-csm", "figure"),
              Output("g-cmean", "figure"), Output("t-cmean", "children"), Output("h-cmean", "children"),
              Input("cfeature", "value"), Input("cbins", "value"), Input("crange", "value"), Input("theme", "value"))
def update_class_explorer(feature, bins, rng, theme):
    t = charts.THEMES[theme]
    d = eda.class_density(feature, bins, rng == "clip")
    train, _ = eda.frames()
    groups = pd.Series(eda.class_group(train[TARGET].to_numpy())).value_counts()
    m, overall = eda.class_means(feature)
    hi, lo = m.loc[m["mean"].idxmax()], m.loc[m["mean"].idxmin()]
    steps = np.sign(np.diff(m["mean"]))
    monotone = (steps >= 0).all() or (steps <= 0).all()
    h_mean = (f"{feature.capitalize()}: highest in class {hi['quality']} ({hi['z']:+.2f} SD), lowest in class "
              f"{lo['quality']} ({lo['z']:+.2f} SD)" + ("" if monotone else ", and not monotone across classes"))
    spread = m["z"].abs().max()
    h_dens = (f"{feature.capitalize()} within each quality class: "
              + ("the classes overlap almost completely" if spread < 0.25 else
                 f"the class means span {m['z'].min():+.2f} to {m['z'].max():+.2f} SD, but the curves overlap"))
    t_dens = table_view(pd.DataFrame({"bin": [span(a, b) for a, b in zip(d["left"], d["right"])],
                                      **{f"quality {g} %": d[g] for g in eda.GROUPS}, "all wines %": d["all"]}),
                        {**{f"quality {g} %": ".1f" for g in eda.GROUPS}, "all wines %": ".1f"})
    t_mean = table_view(m.rename(columns={"lo": "95% CI low", "hi": "95% CI high", "z": "SD from all wines"}),
                        {"wines": ",", "mean": ".4g", "95% CI low": ".4g", "95% CI high": ".4g", "median": ".4g",
                         "SD from all wines": "+.2f"})
    return (charts.class_density(d, feature, t), t_dens, h_dens,
            charts.class_small_multiples(d, feature, groups.to_dict(), t),
            charts.class_means(m, overall, feature, t), t_mean, h_mean)


@app.callback(Output("g-class-average", "figure"), Output("t-class-average", "children"),
              Input("theme", "value"))
def update_class_feature_means(theme):
    t = charts.THEMES[theme]
    means, z = eda.class_feature_means()
    table = means.rename(columns={c: f"quality {c}" for c in means.columns})
    return (charts.class_feature_mean_heatmap(means, z, t),
            table_view(table.rename_axis("feature").reset_index(),
                       {f"quality {c}": ".4g" for c in means.columns}))


if X.available("classes"):
    @app.callback(Output("g-prof", "figure"), Output("t-prof", "children"),
                  Output("g-bnd", "figure"), Output("t-bnd", "children"),
                  Output("g-bm", "figure"), Output("t-bm", "children"),
                  Output("g-ovr", "figure"), Output("t-ovr", "children"),
                  Output("g-bands", "figure"), Output("t-bands", "children"),
                  Output("g-cshap", "figure"), Output("t-cshap", "children"),
                  Input("theme", "value"))
    def update_classes(theme):
        t = charts.THEMES[theme]
        p, bf = X.read("class_profile.csv"), X.read("class_boundary_features.csv")
        bm, o = X.read("class_boundary_models.csv"), X.read("class_one_vs_rest.csv")
        bands = X.read("class_alcohol_bands.csv", index_col=0)
        bands.columns = [int(c) for c in bands.columns]
        cs = X.read("class_shap.csv")
        order = p.pivot(index="feature", columns="quality", values="mean_z")[8].abs().sort_values(ascending=False).index
        t_prof = table_view(p.pivot(index="feature", columns="quality", values="mean_z").loc[order].reset_index()
                            .rename(columns={c: f"quality {c}" for c in eda.CLASSES}),
                            {f"quality {c}": "+.2f" for c in eda.CLASSES})
        A = bf.pivot(index="feature", columns="boundary", values="auc").loc[order]
        t_bnd = table_view(A.reset_index(), {c: ".3f" for c in A.columns})
        t_bm = table_view(bm.rename(columns={"n_lower": "wines (lower)", "n_upper": "wines (upper)",
                                             "auc_all": "pair, all", "auc_alcohol_only": "pair, alcohol only",
                                             "auc_without_alcohol": "pair, no alcohol",
                                             "auc_global_lgbm_reg": "global lgbm_reg", "global_ci_low": "CI low",
                                             "global_ci_high": "CI high"}),
                          {"wines (lower)": ",", "wines (upper)": ",", "pair, all": ".3f",
                           "pair, alcohol only": ".3f", "pair, no alcohol": ".3f", "global lgbm_reg": ".3f",
                           "CI low": ".3f", "CI high": ".3f"})
        t_ovr = table_view(o.rename(columns={"n": "wines", "auc_all": "AUC", "ci_low": "CI low", "ci_high": "CI high",
                                             "auc_alcohol_only": "AUC, alcohol only",
                                             "ks_alcohol_vs_pooled_5_7_p": "alcohol vs 5–7, KS p"}),
                           {"wines": ",", "AUC": ".3f", "CI low": ".3f", "CI high": ".3f", "AUC, alcohol only": ".3f",
                            "alcohol vs 5–7, KS p": ".3g"})
        t_bands = table_view(bands.reset_index().rename(columns={c: f"{c}%" + ("+" if c == 13 else "") for c in
                                                                bands.columns}),
                             {f"{c}%" + ("+" if c == 13 else ""): ".1f" for c in bands.columns})
        t_cshap = table_view(cs[["quality", "n", "mean_prediction", "alcohol", "other 10 features", "shortfall"]]
                             .rename(columns={"n": "wines", "mean_prediction": "mean prediction",
                                              "other 10 features": "other 10", "shortfall": "true − prediction"}),
                             {"wines": ",", "mean prediction": ".3f", "alcohol": "+.3f", "other 10": "+.3f",
                              "true − prediction": "+.2f"})
        return (charts.profile_heatmap(p, t), t_prof, charts.boundary_heatmap(bf, order, t), t_bnd,
                charts.boundary_models(bm, t), t_bm, charts.one_vs_rest(o, t), t_ovr,
                charts.band_mix(bands, t), t_bands, charts.class_shap(cs, t), t_cshap)


if X.available("rq"):
    @app.callback(Output("g-rank", "figure"), Output("t-rank", "children"),
                  Output("g-agree", "figure"), Output("t-agree", "children"),
                  Output("g-plateau", "figure"), Output("t-plateau", "children"),
                  Output("g-pairs", "figure"), Output("t-pairs2", "children"),
                  Output("g-anova", "figure"), Output("t-anova", "children"),
                  Output("g-cons", "figure"), Output("t-cons", "children"),
                  Input("theme", "value"))
    def update_rq(theme):
        t = charts.THEMES[theme]
        imp, ranks = X.importance()
        ag = X.agreement()
        bins, pdp, tests = X.read("rq_alcohol_bins.csv"), X.read("rq_alcohol_pdp.csv"), X.read("rq_alcohol_tests.csv")
        pairs, an, cm = X.read("rq_interactions.csv"), X.read("rq_acid_sugar_anova.csv"), X.read("rq_acid_sugar_models.csv")
        tab_imp = imp[list(X.MEASURES)].rename(columns=X.MEASURES).loc[ranks.mean(axis=1).sort_values().index]
        t_rank = table_view(tab_imp.reset_index().rename(columns={"index": "feature"}),
                            {v: ".4g" for v in X.MEASURES.values()})
        t_agree = table_view(ag.rename(index=X.MEASURES, columns=X.MEASURES).reset_index()
                             .rename(columns={"index": ""}), {v: "+.2f" for v in X.MEASURES.values()})
        t_plateau = html.Div([
            table_view(bins.rename(columns={"lo": "from %", "hi": "to %", "n": "wines", "mean_quality": "mean quality",
                                            "ci_low": "CI low", "ci_high": "CI high",
                                            "mean_shap": "mean alcohol SHAP"}),
                       {"from %": "g", "to %": "g", "wines": ",", "mean quality": ".3f", "CI low": ".3f",
                        "CI high": ".3f", "mean alcohol SHAP": "+.3f"}),
            html.P("Tests. Hinge rows: slope before the knot (mean_a), after it (mean_b), and their difference.",
                   className="sub"),
            table_view(tests, {"mean_a": ".4f", "mean_b": ".4f", "diff": "+.4f", "stat": ".3f", "p": ".3g",
                               "n_a": ",", "n_b": ","})])
        t_pairs = table_view(pairs.head(15).assign(acid_x_sugar=pairs.head(15)["acid_x_sugar"].map({True: "yes",
                                                                                                   False: ""}))
                             .pipe(lambda d: pd.concat([d, pairs[pairs["acid_x_sugar"] & (pairs["rank"] > 15)]
                                                        .assign(acid_x_sugar="yes")])),
                             {"mean_abs": ".5f", "share_of_total_pct": ".2f"})
        t_anova = table_view(an.rename(columns={"r2_sugar_pct": "sugar %", "r2_acid_pct": "acid %",
                                                "r2_additive_pct": "sugar + acid %", "r2_interaction_pct": "grid %",
                                                "interaction_gain_pct": "gain from interaction %"}),
                             {"sugar %": ".3f", "acid %": ".3f", "sugar + acid %": ".3f", "grid %": ".3f",
                              "gain from interaction %": ".3f", "F": ".2f", "p": ".3f", "p_bonferroni": ".3f"})
        g = cm.groupby("variant", sort=False)[["qwk", "vs_additive", "vs_lgbm_reg"]].agg(["mean", "std"])
        g.columns = [f"{a} {b}" for a, b in g.columns]
        t_cons = table_view(g.reset_index(), {c: ("+.4f" if "vs" in c else ".4f") for c in g.columns})
        return (charts.rank_heatmap(ranks, X.MEASURES, t), t_rank, charts.agreement_heatmap(ag, X.MEASURES, t),
                t_agree, charts.alcohol_plateau(bins, pdp, t), t_plateau, charts.interaction_pairs(pairs, t), t_pairs,
                charts.acid_sugar_anova(an, t), t_anova, charts.constrained_models(cm, t), t_cons)


if X.available("imbalance"):
    @app.callback(Output("g-trade", "figure"), Output("t-trade", "children"),
                  Output("g-recall", "figure"), Output("t-recall", "children"),
                  Input("theme", "value"))
    def update_imbalance(theme):
        t = charts.THEMES[theme]
        s = X.imbalance_summary()
        r = X.read("imbalance_recall.csv", index_col=0)
        t_trade = table_view(s[["name", "qwk", "qwk_vs_reg", "balanced_acc", "macro_f1", "recall_3_4",
                                "precision_3_4", "recall_8", "precision_8", "n_pred_3_4", "n_pred_8"]]
                             .rename(columns={"name": "method", "qwk_vs_reg": "vs baseline",
                                              "balanced_acc": "balanced acc.", "macro_f1": "macro F1",
                                              "recall_3_4": "recall 3–4", "precision_3_4": "precision 3–4",
                                              "recall_8": "recall 8", "precision_8": "precision 8",
                                              "n_pred_3_4": "predicted 3–4", "n_pred_8": "predicted 8"}),
                             {"qwk": ".4f", "vs baseline": "+.4f", "balanced acc.": ".3f", "macro F1": ".3f",
                              "recall 3–4": ".1%", "precision 3–4": ".1%", "recall 8": ".1%", "precision 8": ".1%",
                              "predicted 3–4": ",.0f", "predicted 8": ",.0f"})
        rr = (100 * r).rename(index=X.IMBALANCE_NAMES).reset_index().rename(columns={"index": "method"})
        t_recall = table_view(rr, {c: ".1f" for c in rr.columns[1:]})
        return (charts.imbalance_tradeoff(s, t), t_trade, charts.recall_heatmap(r, X.IMBALANCE_NAMES, t), t_recall)


if X.available("losses"):
    @app.callback(Output("g-loss", "figure"), Output("t-loss", "children"), Input("theme", "value"))
    def update_losses(theme):
        t = charts.THEMES[theme]
        ls = X.losses_summary()
        lg = X.read("ordinal_losses_lgbm.csv").groupby("loss")["qwk_cuts"].agg(["mean", "std"])
        tbl = ls[["name", "qwk_cuts", "qwk_cuts_sd", "vs_mse", "seeds_better_than_mse", "qwk_ensemble_10_seeds",
                  "qwk_direct"]].rename(columns={
            "name": "loss", "qwk_cuts": "QWK (cut points)", "qwk_cuts_sd": "SD over seeds", "vs_mse": "vs MSE",
            "seeds_better_than_mse": "seeds > MSE", "qwk_ensemble_10_seeds": "10-seed ensemble",
            "qwk_direct": "QWK (own decision)"})
        t_loss = html.Div([
            table_view(tbl, {"QWK (cut points)": ".4f", "SD over seeds": ".4f", "vs MSE": "+.4f",
                             "seeds > MSE": ".0f", "10-seed ensemble": ".4f", "QWK (own decision)": ".4f"}),
            html.P("LightGBM with a custom objective (3 seeds):", className="sub"),
            table_view(lg.reset_index().rename(columns={"mean": "QWK (cut points)", "std": "SD over seeds"}),
                       {"QWK (cut points)": ".4f", "SD over seeds": ".4f"})])
        return charts.loss_strip(X.read("ordinal_losses.csv"), X.LOSS_NAMES, LGBM_REG_6, t), t_loss


if X.available("hierarchical"):
    @app.callback(Output("g-hier-recall", "figure"), Output("t-hier-recall", "children"),
                  Input("theme", "value"))
    def update_hierarchical(theme):
        t = charts.THEMES[theme]
        recall = X.read("hierarchical_recall.csv").set_index("model")
        recall.columns = [int(c) for c in recall.columns]
        names = {"hierarchical": "Alcohol-routed hierarchy", "single_clf": "Single-stage LightGBM"}
        table = recall.rename(index=names).rename(columns={c: f"quality {c}" for c in recall.columns})
        return (charts.recall_heatmap(recall, names, t),
                table_view(table.reset_index().rename(columns={"model": "model"}),
                           {f"quality {c}": ".1%" for c in recall.columns}))


if X.available("hierarchical_sulfur"):
    @app.callback(Output("g-hier-sulfur-recall", "figure"), Output("t-hier-sulfur-recall", "children"),
                  Input("theme", "value"))
    def update_hierarchical_sulfur(theme):
        t = charts.THEMES[theme]
        recall = X.read("hierarchical_sulfur_recall.csv").set_index("model")
        recall.columns = [int(c) for c in recall.columns]
        names = {"hierarchical_sulfur": "Alcohol + total SO2 hierarchy",
                 "single_clf": "Single-stage LightGBM"}
        table = recall.rename(index=names).rename(columns={c: f"quality {c}" for c in recall.columns})
        return (charts.recall_heatmap(recall, names, t),
                table_view(table.reset_index(),
                           {f"quality {c}": ".1%" for c in recall.columns}))


if X.available("interactions"):
    @app.callback(Output("g-e21", "figure"), Output("t-e21", "children"), Input("theme", "value"))
    def update_e21(theme):
        runs = X.interaction_runs()
        table = runs.groupby("variant", sort=False).agg(
            mean_qwk=("qwk", "mean"), vs_additive=("vs_additive", "mean"), sd=("vs_additive", "std"),
            seeds_better=("vs_additive", lambda d: int((d > 0).sum()))).reset_index()
        return (charts.constrained_models(runs, charts.THEMES[theme]),
                table_view(table.rename(columns={"mean_qwk": "nested-CV QWK", "vs_additive": "vs additive",
                                                 "sd": "SD across seeds", "seeds_better": "seeds better"}),
                           {"nested-CV QWK": ".4f", "vs additive": "+.4f", "SD across seeds": ".4f"}))


if X.available("uci"):
    @app.callback(Output("g-e22-rho", "figure"), Output("t-e22-rho", "children"),
                  Output("g-e22-spread", "figure"), Output("t-e22-spread", "children"), Input("theme", "value"))
    def update_e22(theme):
        t = charts.THEMES[theme]
        rho = X.read("original_vs_competition_quality_correlations.csv").sort_values(
            "uci_spearman_with_quality", key=abs, ascending=False)
        f = X.read("original_vs_competition_features.csv").sort_values("train_iqr_ratio_to_uci")
        t_rho = table_view(rho[["feature", "uci_spearman_with_quality", "competition_spearman_with_quality",
                                "competition_minus_uci"]].rename(columns={
            "uci_spearman_with_quality": "UCI ρ", "competition_spearman_with_quality": "competition ρ",
            "competition_minus_uci": "change"}), {"UCI ρ": "+.3f", "competition ρ": "+.3f", "change": "+.3f"})
        t_spread = table_view(f[["feature", "uci_sd", "competition_train_sd", "train_sd_ratio_to_uci",
                                 "train_iqr_ratio_to_uci", "train_mean_shift_in_uci_sd"]].rename(columns={
            "uci_sd": "UCI SD", "competition_train_sd": "competition SD", "train_sd_ratio_to_uci": "SD ratio",
            "train_iqr_ratio_to_uci": "IQR ratio", "train_mean_shift_in_uci_sd": "mean shift (UCI SDs)"}),
            {"UCI SD": ".4g", "competition SD": ".4g", "SD ratio": ".2f", "IQR ratio": ".2f",
             "mean shift (UCI SDs)": "+.2f"})
        return (charts.paired_dots(rho, "feature", "uci_spearman_with_quality", "competition_spearman_with_quality",
                                   ("UCI red wine", "Competition train"), t, "Spearman correlation with quality",
                                   ref=0),
                t_rho,
                charts.paired_dots(f, "feature", "train_sd_ratio_to_uci", "train_iqr_ratio_to_uci",
                                   ("SD ratio", "IQR ratio (ignores tails)"), t,
                                   "Competition spread ÷ UCI spread", ref=1),
                t_spread)


if X.available("thresholds"):
    @app.callback(Output("g-e23", "figure"), Output("t-e23", "children"),
                  Output("g-e23-recall", "figure"), Output("t-e23-recall", "children"), Input("theme", "value"))
    def update_e23(theme):
        t = charts.THEMES[theme]
        runs = X.read("hierarchical_thresholds.csv").assign(
            name=lambda d: d["method"].map(X.THRESHOLD_NAMES))
        s = X.read("hierarchical_thresholds_summary.csv").set_index("method")
        classes = [3, 4, 5, 6, 7, 8]
        recall = s[[f"recall_{c}_mean" for c in classes]].set_axis(classes, axis=1)
        table = s[["qwk_mean", "qwk_sd_across_seeds", "vs_global_qwk_mean", "accuracy_mean",
                   "balanced_accuracy_mean"]].rename(index=X.THRESHOLD_NAMES).rename_axis("decision rule")
        return (charts.seed_strip(runs, "name", "qwk", t, "Nested-CV QWK (one dot per seed)"),
                table_view(table.reset_index().rename(columns={
                    "qwk_mean": "QWK", "qwk_sd_across_seeds": "SD across seeds", "vs_global_qwk_mean": "vs global",
                    "accuracy_mean": "accuracy", "balanced_accuracy_mean": "balanced accuracy"}),
                    {"QWK": ".4f", "SD across seeds": ".4f", "vs global": "+.4f", "accuracy": ".3f",
                     "balanced accuracy": ".3f"}),
                charts.recall_heatmap(recall, X.THRESHOLD_NAMES, t),
                table_view(recall.rename(index=X.THRESHOLD_NAMES).rename(
                    columns={c: f"quality {c}" for c in classes}).rename_axis("decision rule").reset_index(),
                    {f"quality {c}": ".1%" for c in classes}))


if X.available("specialist"):
    @app.callback(Output("g-e24", "figure"), Output("t-e24", "children"), Input("theme", "value"))
    def update_e24(theme):
        runs = X.read("specialist_56.csv").assign(name=lambda d: d["method"].map(X.SPECIALIST_NAMES))
        wide = runs.pivot(index="seed", columns="name", values="qwk").reset_index()
        wide["change"] = wide[X.SPECIALIST_NAMES["specialist_override"]] - wide[X.SPECIALIST_NAMES["global_classifier"]]
        return (charts.seed_strip(runs, "name", "qwk", charts.THEMES[theme], "CV QWK (one dot per seed)"),
                table_view(wide, {c: ".4f" for c in X.SPECIALIST_NAMES.values()} | {"change": "+.4f"}))


if X.available("class5"):
    @app.callback(Output("g-e25", "figure"), Output("t-e25", "children"), Input("theme", "value"))
    def update_e25(theme):
        tab_ = X.read("class5_vs_rest.csv")
        return (charts.class5_bars(tab_, charts.THEMES[theme]),
                table_view(tab_.rename(columns={
                    "actual_quality": "true class", "n": "wines", "predicted_5_count": "predicted 5",
                    "predicted_not_5_count": "predicted not 5", "predicted_5_pct": "% predicted 5",
                    "predicted_not_5_pct": "% predicted not 5"}),
                    {"wines": ",", "predicted 5": ",", "predicted not 5": ",", "% predicted 5": ".1f",
                     "% predicted not 5": ".1f"}))


if X.available("tree"):
    @app.callback(Output("g-e26-cm", "figure"), Output("t-e26-cm", "children"),
                  Output("g-e26-folds", "figure"), Output("t-e26-folds", "children"), Input("theme", "value"))
    def update_e26(theme):
        t = charts.THEMES[theme]
        counts, labels = X.tree_confusion()
        cm = pd.DataFrame(counts, columns=[f"pred {c}" for c in labels])
        cm.insert(0, "true class", labels)
        cv = X.read("single_tree_regressor_cv.csv").assign(name=lambda d: "fold " + d["fold"].astype(str))
        folds = cv[["fold", "tree_max_depth", "tree_min_samples_leaf", "tree_leaves", "tree_outer_qwk",
                    "lgbm_outer_qwk", "qwk_delta_tree_minus_lgbm"]].rename(columns={
            "tree_max_depth": "depth", "tree_min_samples_leaf": "min leaf", "tree_leaves": "leaves",
            "tree_outer_qwk": "tree QWK", "lgbm_outer_qwk": "LightGBM QWK", "qwk_delta_tree_minus_lgbm": "tree − LGBM"})
        return (charts.confusion({"confusion": counts, "by_class": pd.DataFrame({"quality": labels})}, t),
                table_view(cm, {c: "," for c in cm.columns[1:]}),
                charts.paired_dots(cv, "name", "tree_outer_qwk", "lgbm_outer_qwk", ("Single tree", "LightGBM"), t,
                                   "Outer-fold QWK", height=300),
                table_view(folds, {"tree QWK": ".4f", "LightGBM QWK": ".4f", "tree − LGBM": "+.4f"}))


if X.available("face"):
    @app.callback(Output("g-e27-alc", "figure"), Output("t-e27-alc", "children"),
                  Output("g-e27-local", "figure"), Output("t-e27-local", "children"),
                  Output("g-e27-imp", "figure"), Output("t-e27-imp", "children"),
                  Output("g-e27-qwk", "figure"), Output("t-e27-qwk", "children"),
                  Output("g-e27-cm", "figure"), Output("t-e27-cm", "children"), Input("theme", "value"))
    def update_e27(theme):
        t = charts.THEMES[theme]
        dep = X.read("mlp_face_alcohol.csv")
        bands = dep.assign(band=np.floor(dep["alcohol"]).clip(upper=13)).groupby("band").agg(
            wines=("face_alcohol", "size"), mean=("face_alcohol", "mean"), sd=("face_alcohol", "std")).reset_index()
        local = X.read("mlp_face_local.csv")
        lt = pd.DataFrame({"feature": FEATURES, **{
            f"wine predicted {int(r['predicted_class'])}": [f"{r[f]:.3g} → {r[f'face: {f}']:+.3f}" for f in FEATURES]
            for _, r in local.iterrows()}})
        imp = X.read("mlp_face_importance.csv")
        runs = X.face_seed_runs()
        s = X.read("mlp_face_summary.csv")
        lgbm = s.loc[s["variant"] == "reference", "qwk_mean"].iloc[0]
        counts, labels = X.face_confusion()
        cm = pd.DataFrame(counts, columns=[f"pred {c}" for c in labels])
        cm.insert(0, "true class", labels)
        return (charts.face_alcohol(dep, t),
                table_view(bands.rename(columns={"band": "alcohol band (13 = 13%+)", "mean": "mean contribution",
                                                 "sd": "SD"}), {"mean contribution": "+.3f", "SD": ".3f"}),
                charts.face_local(local, FEATURES, t),
                table_view(lt.rename(columns={c: c + " (value → contribution)" for c in lt.columns[1:]})),
                charts.paired_dots(imp, "feature", "face_share_pct", "shap_share_pct_lgbm_reg",
                                   ("FACE, MLP", "TreeSHAP, lgbm_reg"), t, "Share of total mean |attribution| (%)"),
                table_view(imp[["feature", "face_share_pct", "shap_share_pct_lgbm_reg", "face_rank", "shap_rank"]]
                           .rename(columns={"face_share_pct": "FACE %", "shap_share_pct_lgbm_reg": "SHAP %",
                                            "face_rank": "FACE rank", "shap_rank": "SHAP rank"}),
                           {"FACE %": ".1f", "SHAP %": ".1f"}),
                charts.seed_strip(runs, "name", "qwk", t, "Nested-CV QWK (one dot per seed)", ref=lgbm,
                                  ref_label=f"lgbm_reg {lgbm:.4f}"),
                table_view(s.drop(columns=["vs_lgbm_reg_sd"]).rename(columns={
                    "qwk_mean": "QWK", "qwk_sd_over_folds": "SD over folds", "vs_lgbm_reg": "vs lgbm_reg",
                    "folds_better_than_lgbm": "folds better", "mean_epochs": "epochs",
                    "collapsed_fits_refitted": "dead fits refitted"}),
                    {"QWK": ".4f", "SD over folds": ".4f", "vs lgbm_reg": "+.4f", "rmse": ".4f", "epochs": ".0f",
                     "folds better": ".0f", "dead fits refitted": ".0f"}),
                charts.confusion({"confusion": counts, "by_class": pd.DataFrame({"quality": labels})}, t),
                table_view(cm, {c: "," for c in cm.columns[1:]}))


if X.available("noalc"):
    @app.callback(Output("g-e28-imp", "figure"), Output("t-e28-imp", "children"),
                  Output("g-e28-qwk", "figure"), Output("t-e28-qwk", "children"),
                  Output("g-e28-cm", "figure"), Output("t-e28-cm", "children"), Input("theme", "value"))
    def update_e28(theme):
        t = charts.THEMES[theme]
        imp = X.read("mlp_no_alcohol_importance.csv")
        s = X.read("mlp_no_alcohol_summary.csv")
        runs = s[s["model"].str.contains("seed \\d", regex=True)].copy()
        runs["name"] = "MLP without alcohol"
        runs["seed"] = runs["model"].str.extract(r"seed (\d)", expand=False).astype(int)
        lgb0 = s.loc[s["model"] == "LightGBM without alcohol (E13)", "qwk_mean"].iloc[0]
        counts, labels = X.noalc_confusion()
        cm = pd.DataFrame(counts, columns=[f"pred {c}" for c in labels])
        cm.insert(0, "true class", labels)
        return (charts.paired_dots(imp, "feature", "face_mean_abs", "face_mean_abs_with_alcohol_e27",
                                   ("without alcohol", "with alcohol (E27)"), t, "FACE mean |contribution|"),
                table_view(imp[["feature", "face_mean_abs", "face_share_pct", "face_mean_abs_with_alcohol_e27",
                                "spearman_with_alcohol", "spearman_with_quality"]].rename(columns={
                    "face_mean_abs": "FACE |c|", "face_share_pct": "share %",
                    "face_mean_abs_with_alcohol_e27": "FACE |c| in E27", "spearman_with_alcohol": "ρ alcohol",
                    "spearman_with_quality": "ρ quality"}),
                    {"FACE |c|": ".3f", "share %": ".1f", "FACE |c| in E27": ".3f", "ρ alcohol": "+.3f",
                     "ρ quality": "+.3f"}),
                charts.seed_strip(runs, "name", "qwk_mean", t, "Nested-CV QWK (one dot per seed)", ref=lgb0,
                                  ref_label=f"LightGBM without alcohol {lgb0:.4f}"),
                table_view(s.drop(columns=["dead_fits_refitted"]).rename(columns={
                    "qwk_mean": "QWK", "qwk_sd_over_folds": "SD over folds", "vs_lgbm_reg": "vs lgbm_reg",
                    "spearman_with_alcohol": "ρ alcohol", "spearman_with_quality": "ρ quality",
                    "mean_epochs": "epochs"}),
                    {"QWK": ".4f", "SD over folds": ".4f", "vs lgbm_reg": "+.4f", "rmse": ".4f", "ρ alcohol": ".3f",
                     "ρ quality": ".3f", "epochs": ".0f"}),
                charts.confusion({"confusion": counts, "by_class": pd.DataFrame({"quality": labels})}, t),
                table_view(cm, {c: "," for c in cm.columns[1:]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    app.run(debug=args.debug, port=args.port)
