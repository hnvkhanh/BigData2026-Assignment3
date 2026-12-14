"""Plotly figures for the EDA dashboard, and the colours they use in light and dark mode.

Colour jobs (all from one validated palette):
- train vs test, model families, true vs predicted: categorical slots 1-3 (blue, orange, aqua)
- quality class groups 3-4 .. 8: a one-hue ordinal blue ramp, darker = higher in light mode, lighter = higher
  in dark mode
- correlations and above/below-average quality: diverging red <- grey -> blue
- confusion matrix (share of a class): one-hue sequential blue, light to dark (dark to light in dark mode)
- context (wine counts, control thresholds): a neutral grey
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from eda import FEATURES, GROUPS

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
        "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "muted": "#9c9c9c",
        "neg": "#ec4647", "mid": "#efefef", "pos": "#257de0",
        "ordinal": ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
        "sequential": ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "s1": "#338ced", "s2": "#e76624", "s3": "#00a888", "muted": "#666666",
        "neg": "#eb6263", "mid": "#383838", "pos": "#338ced",
        "ordinal": ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"],
        "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#84b9f3", "#cce3fd"],
    },
}


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def diverging(t):
    return [[0.0, t["neg"]], [0.5, t["mid"]], [1.0, t["pos"]]]


def style(fig, t, height=340, legend=False, unified=False):
    """Shared chrome: surface background, hairline grid, secondary-ink axes, system sans."""
    fig.update_layout(
        template="none", height=height, autosize=True,
        margin=dict(l=60, r=20, t=40 if legend else 16, b=52),
        paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        font=dict(family=FONT, size=12, color=t["ink2"]),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["axis"], font=dict(family=FONT, size=12, color=t["ink"])),
        showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(color=t["ink2"]), itemclick="toggleothers"),
        hovermode="x unified" if unified else "closest",
    )
    fig.update_xaxes(showgrid=False, showline=True, linecolor=t["axis"], linewidth=1, zeroline=False, ticks="",
                     tickfont=dict(color=t["ink2"]), title_font=dict(color=t["ink2"]),
                     showspikes=unified, spikemode="across", spikethickness=1, spikecolor=t["axis"],
                     spikedash="solid", spikesnap="data")
    fig.update_yaxes(showgrid=True, gridcolor=t["grid"], gridwidth=1, showline=False, zeroline=False, ticks="",
                     tickfont=dict(color=t["ink2"]), title_font=dict(color=t["ink2"]), separatethousands=True)
    return fig


def ref_line(fig, t, axis, value, label, annotation_position=None, layer="below", **where):
    """Dashed reference line in the secondary ink, ending in its name and number. The default layer draws it under
    the data (plotly.js does not render layer="between" here); use "above" over bars."""
    kw = dict(line=dict(color=t["ink2"], width=1.5, dash="6px,4px"), annotation_text=label,
              annotation_font=dict(color=t["ink2"], size=11), layer=layer, **where)
    if axis == "y":
        fig.add_hline(y=value, annotation_position=annotation_position or "top right", **kw)
    else:
        fig.add_vline(x=value, annotation_position=annotation_position or "top", **kw)


# ------------------------------------------------------------------------------------------------ overview
def class_counts(df, t):
    fig = go.Figure(go.Bar(
        x=df["quality"].astype(str), y=df["wines"], marker=dict(color=t["s1"], cornerradius=4),
        text=[f"{v:,}" for v in df["wines"]], textposition="outside", textfont=dict(color=t["ink"]), cliponaxis=False,
        customdata=100 * df["share"],
        hovertemplate="<b>%{y:,} wines</b> · %{customdata:.1f}%<br>Quality %{x}<extra></extra>"))
    style(fig, t, height=320)
    fig.update_layout(bargap=0.6)
    fig.update_xaxes(title_text="Quality class", type="category")
    fig.update_yaxes(title_text="Wines", rangemode="tozero")
    return fig


def target_correlation(df, t, method):
    colors = [t["pos"] if r >= 0 else t["neg"] for r in df["r"]]
    fig = go.Figure(go.Bar(
        x=df["r"], y=df["feature"], orientation="h", marker=dict(color=colors, cornerradius=4),
        text=[f"{r:+.3f}" for r in df["r"]], textposition="outside", textfont=dict(color=t["ink"]), cliponaxis=False,
        customdata=np.c_[df["lo"], df["hi"]],
        hovertemplate=("<b>%{x:+.3f}</b> " + method + "<br>%{y}<br>95% CI %{customdata[0]:+.3f} to "
                       "%{customdata[1]:+.3f}<extra></extra>")))
    style(fig, t, height=360)
    fig.update_layout(bargap=0.45, margin=dict(l=150, r=60))
    lim = max(0.1, df["r"].abs().max() * 1.25)
    fig.update_xaxes(title_text=f"{method.capitalize()} correlation with quality", range=[-lim, lim],
                     showgrid=True, gridcolor=t["grid"], zeroline=True, zerolinecolor=t["axis"], zerolinewidth=1,
                     showline=False)
    fig.update_yaxes(showgrid=False)
    return fig


# ------------------------------------------------------------------------------------------------ one feature
def density(df, feature, t):
    fig = go.Figure()
    for col, name, color in (("train_pct", "Train", t["s1"]), ("test_pct", "Test", t["s2"])):
        fig.add_trace(go.Scatter(
            x=df["center"], y=df[col], name=name, mode="lines", line=dict(color=color, width=2, shape="spline",
                                                                          smoothing=0.3),
            hovertemplate="<b>%{y:.2f}%</b> of " + name.lower() + " wines<extra></extra>"))
    style(fig, t, height=320, legend=True, unified=True)
    fig.update_xaxes(title_text=feature, hoverformat=".4~f")
    fig.update_yaxes(title_text="Share of wines (%)", rangemode="tozero")
    return fig


def by_class(df, feature, t, yrange=None):
    fig = go.Figure(go.Box(
        x=df["quality"].astype(str), q1=df["q1"], median=df["median"], q3=df["q3"], mean=df["mean"],
        lowerfence=df["lowerfence"], upperfence=df["upperfence"], boxmean=True, name=feature,
        marker=dict(color=t["s1"]), line=dict(color=t["s1"], width=1.5), fillcolor=rgba(t["s1"], 0.12),
        hoverinfo="y"))
    style(fig, t, height=320)
    fig.update_layout(boxgap=0.5)
    fig.update_xaxes(title_text="Quality class", type="category")
    fig.update_yaxes(title_text=feature, range=yrange)
    return fig


def binned_quality(df, feature, overall, t):
    ok = df[df["enough"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=np.r_[ok["center"], ok["center"][::-1]], y=np.r_[ok["hi"], ok["lo"][::-1]], fill="toself",
        fillcolor=rgba(t["s1"], 0.12), line=dict(width=0), hoverinfo="skip", name="95% CI"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ok["center"], y=ok["mean"], mode="lines+markers", name="Mean quality",
        line=dict(color=t["s1"], width=2), marker=dict(size=8, color=t["s1"], line=dict(color=t["surface"], width=2)),
        customdata=np.c_[ok["wines"], ok["lo"], ok["hi"]],
        hovertemplate=("<b>%{y:.2f}</b> mean quality (95% CI %{customdata[1]:.2f}–%{customdata[2]:.2f})"
                       "<br>%{customdata[0]:,} wines<extra></extra>")), row=1, col=1)
    fig.add_trace(go.Bar(
        x=df["center"], y=df["wines"], width=(df["right"] - df["left"]) * 0.8, name="Wines",
        marker=dict(color=t["muted"], cornerradius=2),
        hovertemplate="<b>%{y:,}</b> wines in bin<extra></extra>"), row=2, col=1)
    style(fig, t, height=420, unified=True)
    ref_line(fig, t, "y", overall, f"Overall mean {overall:.2f}", row=1, col=1)
    fig.update_xaxes(title_text=feature, row=2, col=1, hoverformat=".4~f")
    fig.update_xaxes(showline=False, row=1, col=1)
    fig.update_yaxes(title_text="Mean quality", row=1, col=1)
    fig.update_yaxes(title_text="Wines", row=2, col=1, rangemode="tozero")
    return fig


def composition(df, feature, t):
    ok = df[df["enough"]]
    width = (ok["right"] - ok["left"]) * 0.92
    fig = go.Figure()
    for g, color in zip(GROUPS, t["ordinal"]):
        fig.add_trace(go.Bar(
            x=ok["center"], y=100 * ok[g], width=width, name=f"Quality {g}",
            marker=dict(color=color, line=dict(color=t["surface"], width=1)),
            customdata=ok["wines"],
            hovertemplate="<b>%{y:.1f}%</b> quality " + g + "<extra></extra>"))
    style(fig, t, height=340, legend=True, unified=True)
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_xaxes(title_text=feature, hoverformat=".4~f")
    fig.update_yaxes(title_text="Share of wines in bin (%)", range=[0, 100], ticksuffix="%")
    return fig


# ------------------------------------------------------------------------------------------------ correlations
def correlation_heatmap(m, t, method):
    labels = list(m.columns)
    z = m.to_numpy().copy()
    z[np.triu_indices_from(z)] = np.nan  # lower triangle only: each pair once, no diagonal
    z = z[1:, :-1]                       # the first row and last column of a lower triangle are empty
    text = np.where(np.abs(np.nan_to_num(z)) >= 0.2, np.vectorize(lambda v: f"{v:+.2f}")(np.nan_to_num(z)), "")
    fig = go.Figure(go.Heatmap(
        z=z, x=labels[:-1], y=labels[1:], zmin=-1, zmax=1, colorscale=diverging(t), xgap=2, ygap=2, text=text,
        texttemplate="%{text}", textfont=dict(color=t["ink"], size=11), hoverongaps=False,
        colorbar=dict(title=dict(text=method.capitalize(), font=dict(color=t["ink2"])), thickness=10,
                      outlinewidth=0, tickfont=dict(color=t["ink2"]), tickvals=[-1, -0.5, 0, 0.5, 1]),
        hovertemplate="<b>%{z:+.3f}</b><br>%{y} × %{x}<extra></extra>"))
    style(fig, t, height=560)
    fig.update_layout(margin=dict(l=150, r=20, t=16, b=150))
    fig.update_xaxes(showline=False, tickangle=-40)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def bivariate(g, fx, fy, t):
    dev = np.nanmax(np.abs(g["mean"] - g["overall"])) if np.isfinite(g["mean"]).any() else 1.0
    fig = go.Figure(go.Heatmap(
        z=g["mean"], x=g["x"], y=g["y"], zmid=g["overall"], zmin=g["overall"] - dev, zmax=g["overall"] + dev,
        colorscale=diverging(t), xgap=1, ygap=1, customdata=g["count"], hoverongaps=False,
        colorbar=dict(title=dict(text="Mean quality", font=dict(color=t["ink2"])), thickness=10, outlinewidth=0,
                      tickfont=dict(color=t["ink2"])),
        hovertemplate=("<b>%{z:.2f}</b> mean quality<br>%{customdata:,} wines<br>" + fx + " ≈ %{x:.4~f}<br>"
                       + fy + " ≈ %{y:.4~f}<extra></extra>")))
    style(fig, t, height=460)
    fig.update_xaxes(title_text=fx)
    fig.update_yaxes(title_text=fy, showgrid=False)
    return fig


# ------------------------------------------------------------------------------------------------ alcohol
def alcohol_profile(prof, bands, t):
    ok = prof[prof["enough"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.r_[ok["alcohol"], ok["alcohol"][::-1]], y=np.r_[ok["hi"], ok["lo"][::-1]], fill="toself",
        fillcolor=rgba(t["s1"], 0.12), line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=ok["alcohol"], y=ok["mean"], mode="lines+markers", name="Mean quality at each alcohol value",
        line=dict(color=t["s1"], width=2), marker=dict(size=8, color=t["s1"], line=dict(color=t["surface"], width=2)),
        customdata=np.c_[ok["wines"], ok["lo"], ok["hi"]],
        hovertemplate=("<b>%{y:.2f}</b> at %{x:.2f}% (95% CI %{customdata[1]:.2f}–%{customdata[2]:.2f})"
                       "<br>%{customdata[0]:,} wines<extra></extra>")))
    b = bands[bands["enough"] & (bands["band"] >= ok["alcohol"].min() - 1)]
    xs, ys = [], []
    for _, r in b.iterrows():
        lo = max(r["band"], ok["alcohol"].min())
        hi = min(r["band"] + 0.9, ok["alcohol"].max())
        if hi <= lo:
            continue
        xs += [lo, hi, None]
        ys += [r["mean"], r["mean"], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Mean of the whole-number band",
                             line=dict(color=t["s2"], width=2), hoverinfo="skip"))
    style(fig, t, height=400, legend=True)
    for v in (10, 11, 12):
        ref_line(fig, t, "x", v - 0.05, f"{v}%", annotation_position="bottom right")
    fig.update_xaxes(title_text="Alcohol (% vol)", dtick=0.5)
    fig.update_yaxes(title_text="Mean quality")
    return fig


def alcohol_jumps(j, t):
    labels = [f"{v:g}%" for v in j["threshold"]]
    fig = go.Figure()
    for whole, name, color in ((True, "Whole-number threshold", t["s1"]),
                               (False, "Half-number threshold (control)", t["muted"])):
        s = j[j["whole"] == whole]
        fig.add_trace(go.Bar(
            x=[f"{v:g}%" for v in s["threshold"]], y=s["jump"], name=name, marker=dict(color=color, cornerradius=4),
            text=[f"{v:+.2f}" for v in s["jump"]], textposition="outside", textfont=dict(color=t["ink"]),
            cliponaxis=False, customdata=np.c_[s["lo"], s["hi"], s["below_mean"], s["above_mean"]],
            hovertemplate=("<b>%{y:+.2f}</b> quality (95% CI %{customdata[0]:+.2f} to %{customdata[1]:+.2f})"
                           "<br>%{customdata[2]:.2f} just below → %{customdata[3]:.2f} just above %{x}"
                           "<extra></extra>")))
    style(fig, t, height=340, legend=True)
    fig.update_layout(bargap=0.55, barmode="overlay")
    fig.update_xaxes(title_text="Threshold", type="category", categoryorder="array", categoryarray=labels)
    fig.update_yaxes(title_text="Jump in mean quality", zeroline=True, zerolinecolor=t["axis"], zerolinewidth=1)
    return fig


# ------------------------------------------------------------------------------------------------ data quality
def ks(df, crit, t):
    fig = go.Figure(go.Bar(
        x=df["ks"], y=df["feature"], orientation="h", marker=dict(color=t["s1"], cornerradius=4),
        customdata=np.c_[df["p"], df["smd"]],
        hovertemplate=("<b>KS %{x:.4f}</b> (p = %{customdata[0]:.3f})<br>%{y}<br>"
                       "test mean − train mean = %{customdata[1]:+.3f} SD<extra></extra>")))
    style(fig, t, height=380)
    fig.update_layout(bargap=0.45, margin=dict(l=150, r=30, t=36))
    ref_line(fig, t, "x", crit, f"5% critical value {crit:.4f}", annotation_position="top", layer="above")
    fig.update_xaxes(title_text="Kolmogorov–Smirnov statistic, train vs test", rangemode="tozero",
                     range=[0, max(crit, df["ks"].max()) * 1.35], showgrid=True, gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def small_multiples(dens, t):
    fig = make_subplots(rows=3, cols=4, subplot_titles=FEATURES, horizontal_spacing=0.05, vertical_spacing=0.11)
    for i, f in enumerate(FEATURES):
        r, c = divmod(i, 4)
        d = dens[f]
        for col, name, color in (("train_pct", "Train", t["s1"]), ("test_pct", "Test", t["s2"])):
            fig.add_trace(go.Scatter(
                x=d["center"], y=d[col], name=name, legendgroup=name, showlegend=(i == 0), mode="lines",
                line=dict(color=color, width=2, shape="spline", smoothing=0.3),
                hovertemplate="<b>%{y:.2f}%</b> of " + name.lower() + " wines<extra></extra>"),
                row=r + 1, col=c + 1)
    style(fig, t, height=660, legend=True, unified=True)
    fig.update_layout(margin=dict(t=64), legend=dict(y=1.06))
    fig.update_annotations(font=dict(color=t["ink"], size=12))
    fig.update_xaxes(tickfont=dict(size=10), hoverformat=".4~f")
    fig.update_yaxes(tickfont=dict(size=10), rangemode="tozero", ticksuffix="%")
    return fig


# ------------------------------------------------------------------------------------------------ models
def sequential(t):
    steps = t["sequential"]
    return [[i / (len(steps) - 1), c] for i, c in enumerate(steps)]


def leaderboard(lb, t, families, band_only):
    colors = dict(zip(families, (t["s1"], t["s2"], t["s3"])))
    fig = go.Figure()
    for fam in families:
        d = lb[lb["family"] == fam]
        fig.add_trace(go.Scatter(
            x=d["qwk_mean"], y=d["label"], mode="markers", name=fam,
            marker=dict(size=10, color=colors[fam], line=dict(color=t["surface"], width=2)),
            error_x=dict(type="data", array=d["qwk_std"], color=rgba(colors[fam], 0.45), thickness=1.5, width=0),
            customdata=np.c_[d["qwk_std"], d["nll"].fillna(-1), d["public_lb"].fillna(-1)],
            hovertemplate=("<b>%{x:.4f}</b> ± %{customdata[0]:.4f} nested-CV QWK<br>%{y}"
                           "<extra>" + fam + "</extra>")))
    style(fig, t, height=max(420, 24 * len(lb) + 120), legend=True)
    fig.update_layout(margin=dict(l=300, r=30, t=40))
    ref_line(fig, t, "x", band_only, f"Alcohol band alone {band_only:.4f}", annotation_position="top left")
    fig.update_xaxes(title_text="Nested-CV QWK (dot = mean of 5 folds, line = ± 1 SD)", showgrid=True,
                     gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=list(lb["label"]))
    return fig


def driver_bars(d, t):
    d = d.sort_values("perm_loss")
    fig = go.Figure(go.Bar(
        x=d["perm_loss"], y=d["feature"], orientation="h", marker=dict(color=t["s1"], cornerradius=4),
        # label losses only; a negative value (the score went up) is in the hover and the table view
        text=[(f"{v:.3f}" if v >= 0.01 else f"{v:.4f}") if v > 0 else "" for v in d["perm_loss"]],
        textposition="outside",
        textfont=dict(color=t["ink"]), cliponaxis=False, customdata=np.c_[d["perm_loss_sd"]],
        hovertemplate="<b>%{x:.4f} QWK lost</b> when shuffled (± %{customdata[0]:.4f})<br>%{y}<extra></extra>"))
    style(fig, t, height=380)
    fig.update_layout(bargap=0.4, margin=dict(l=150, r=70))
    fig.update_xaxes(title_text="QWK lost when the feature is shuffled", rangemode="tozero", showgrid=True,
                     gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def driver_zoom(d, seed_sd, t):
    d = d[d["feature"] != "alcohol"].sort_values("perm_loss")
    fig = go.Figure()
    for col, sd, name, color in (("perm_loss", "perm_loss_sd", "Shuffled at prediction time", t["s1"]),
                                 ("drop_loss", "drop_loss_sd", "Left out of training", t["s2"])):
        fig.add_trace(go.Bar(
            x=d[col], y=d["feature"], orientation="h", name=name, marker=dict(color=color, cornerradius=3),
            customdata=np.c_[d[sd]],
            hovertemplate="<b>%{x:+.4f} QWK</b> (± %{customdata[0]:.4f})<br>%{y}<extra>" + name + "</extra>"))
    style(fig, t, height=420, legend=True)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, margin=dict(l=150, r=30, t=40))
    ref_line(fig, t, "x", seed_sd, f"Seed noise ±{seed_sd:.4f}", annotation_position="bottom right", layer="above")
    fig.update_xaxes(title_text="QWK lost (negative = the score went up)", showgrid=True, gridcolor=t["grid"],
                     zeroline=True, zerolinecolor=t["axis"], zerolinewidth=1)
    fig.update_yaxes(showgrid=False)
    return fig


def forward(f, full, seed_mean, t):
    labels = [a if i == 0 else f"+ {a}" for i, a in enumerate(f["added"])]
    fig = go.Figure(go.Scatter(
        x=labels, y=f["qwk"], mode="lines+markers", line=dict(color=t["s1"], width=2),
        marker=dict(size=9, color=t["s1"], line=dict(color=t["surface"], width=2)),
        customdata=np.c_[f["gain"], f["gain_sd"]],
        hovertemplate=("<b>%{y:.4f}</b> nested-CV QWK<br>%{x}<br>change %{customdata[0]:+.4f} "
                       "(± %{customdata[1]:.4f} over folds)<extra></extra>")))
    style(fig, t, height=380)
    fig.update_layout(margin=dict(b=110))
    ref_line(fig, t, "y", full, f"All 11 features, seed 42: {full:.4f}", annotation_position="top left")
    ref_line(fig, t, "y", seed_mean, f"Same model, 5 other seeds: {seed_mean:.4f}",
             annotation_position="bottom right")
    fig.update_xaxes(type="category", tickangle=-35, title_text="")
    fig.update_yaxes(title_text="Nested-CV QWK")
    return fig


def variants(v, t):
    v = v.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=v["qwk"], y=v["variant"], orientation="h", marker=dict(color=t["s1"], cornerradius=4),
        text=[f"{q:.4f}" for q in v["qwk"]], textposition="outside", textfont=dict(color=t["ink"]),
        cliponaxis=False, customdata=np.c_[v["qwk_sd"], v["vs_full"], v["vs_full_sd"]],
        hovertemplate=("<b>%{x:.4f}</b> ± %{customdata[0]:.4f}<br>%{y}<br>vs all 11 features: "
                       "%{customdata[1]:+.4f} (± %{customdata[2]:.4f}, paired)<extra></extra>")))
    style(fig, t, height=340)
    fig.update_layout(bargap=0.4, margin=dict(l=270, r=60))
    fig.update_xaxes(title_text="Nested-CV QWK", range=[0, 0.47], showgrid=True, gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False)
    return fig


def confusion(e, t):
    O = e["confusion"]
    share = O / O.sum(1, keepdims=True)
    labels = [str(c) for c in e["by_class"]["quality"]]
    fig = go.Figure(go.Heatmap(
        z=100 * share, x=labels, y=labels, zmin=0, zmax=100, colorscale=sequential(t), xgap=2, ygap=2,
        customdata=O,
        colorbar=dict(title=dict(text="% of true class", font=dict(color=t["ink2"])), thickness=10,
                      outlinewidth=0, tickfont=dict(color=t["ink2"]), ticksuffix="%"),
        hovertemplate="<b>%{z:.1f}%</b> of true %{y} predicted as %{x}<br>%{customdata:,} wines<extra></extra>"))
    style(fig, t, height=400)
    # labels inside a fill: white on the dark steps, near-black on the light ones (dark steps hold high shares in
    # light mode and low shares in dark mode)
    dark_fill = (lambda v: v >= 0.25) if t["surface"] == "#ffffff" else (lambda v: v < 0.6)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if share[i, j] >= 0.005:
                # numeric positions: on a category axis the string "5" would be read as position 5, not class 5
                fig.add_annotation(x=j, y=i, text=f"{share[i, j]:.0%}", showarrow=False,
                                   font=dict(size=12, color="#ffffff" if dark_fill(share[i, j]) else "#0b0b0b"))
    fig.update_xaxes(title_text="Predicted class", type="category", showline=False)
    fig.update_yaxes(title_text="True class", type="category", autorange="reversed", showgrid=False)
    return fig


def score_by_class(e, t):
    b = e["by_class"]
    fig = go.Figure(go.Box(
        x=b["quality"].astype(str), q1=b["q1"], median=b["median"], q3=b["q3"], mean=b["mean_score"],
        lowerfence=b["p05"], upperfence=b["p95"], boxmean=True, name="Model score",
        marker=dict(color=t["s1"]), line=dict(color=t["s1"], width=1.5), fillcolor=rgba(t["s1"], 0.12),
        hoverinfo="y"))
    style(fig, t, height=400)
    fig.update_layout(boxgap=0.5, margin=dict(r=110))
    for i, c in enumerate(e["cuts"]):
        lo, hi = b["quality"].iloc[i], b["quality"].iloc[i + 1]
        ref_line(fig, t, "y", c, f"{lo}|{hi} cut {c:.2f}", annotation_position="right")
    fig.update_xaxes(title_text="True quality class", type="category")
    fig.update_yaxes(title_text="Model score (out of fold)")
    return fig


def class_shares(e, t):
    b = e["by_class"]
    fig = go.Figure()
    for col, name, color in (("share_wines", "Share of wines", t["s1"]),
                             ("share_predicted", "Share of predictions", t["s2"]),
                             ("share_penalty", "Share of the QWK penalty", t["s3"])):
        fig.add_trace(go.Bar(
            x=b["quality"].astype(str), y=100 * b[col], name=name, marker=dict(color=color, cornerradius=3),
            hovertemplate="<b>%{y:.1f}%</b> " + name.lower() + "<br>True class %{x}<extra></extra>"))
    style(fig, t, height=380, legend=True)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(title_text="Quality class", type="category")
    fig.update_yaxes(title_text="Percent", ticksuffix="%", rangemode="tozero")
    return fig


# ------------------------------------------------------------------------------------------------ by class
def heat_text_color(v, vmax, t):
    """Readable label on a diverging cell: white on the saturated ends, the ink on the light middle."""
    return "#ffffff" if abs(v) > 0.6 * vmax else t["ink"]


def class_density(d, feature, t):
    fig = go.Figure()
    for g, color in zip(GROUPS, t["ordinal"]):
        fig.add_trace(go.Scatter(
            x=d["center"], y=d[g], name=f"Quality {g}", mode="lines",
            line=dict(color=color, width=2, shape="spline", smoothing=0.3),
            hovertemplate="<b>%{y:.1f}%</b> of quality " + g + " wines<extra></extra>"))
    style(fig, t, height=380, legend=True, unified=True)
    fig.update_xaxes(title_text=feature, hoverformat=".4~f")
    fig.update_yaxes(title_text="Share of the class's wines (%)", rangemode="tozero", ticksuffix="%")
    return fig


def class_small_multiples(d, feature, counts, t):
    fig = make_subplots(rows=1, cols=len(GROUPS), shared_yaxes=True, horizontal_spacing=0.025,
                        subplot_titles=[f"Quality {g} (n={counts[g]:,})" for g in GROUPS])
    width = (d["right"] - d["left"]) * 0.85
    for i, g in enumerate(GROUPS):
        fig.add_trace(go.Bar(
            x=d["center"], y=d[g], width=width, name="This class", legendgroup="c", showlegend=(i == 0),
            marker=dict(color=t["s1"], cornerradius=2),
            hovertemplate="<b>%{y:.1f}%</b> of quality " + g + " wines<extra></extra>"), row=1, col=i + 1)
        fig.add_trace(go.Scatter(
            x=d["center"], y=d["all"], name="All wines", legendgroup="a", showlegend=(i == 0), mode="lines",
            line=dict(color=t["ink2"], width=1.5, dash="6px,4px", shape="hv"),
            hovertemplate="%{y:.1f}% of all wines<extra></extra>"), row=1, col=i + 1)
    style(fig, t, height=320, legend=True, unified=True)
    fig.update_layout(bargap=0, margin=dict(t=72, l=60), legend=dict(y=1.14))
    fig.update_annotations(font=dict(color=t["ink"], size=12))
    fig.update_xaxes(tickfont=dict(size=10), hoverformat=".4~f", nticks=4)
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    fig.update_yaxes(title_text="Share of the class (%)", row=1, col=1)
    fig.add_annotation(text=feature, x=0.5, y=-0.2, xref="paper", yref="paper", showarrow=False,
                       font=dict(color=t["ink2"], size=12))
    return fig


def class_means(m, overall, feature, t):
    fig = go.Figure(go.Scatter(
        x=m["quality"].astype(str), y=m["mean"], mode="markers", name="Mean",
        marker=dict(size=11, color=t["s1"], line=dict(color=t["surface"], width=2)),
        error_y=dict(type="data", symmetric=False, array=m["hi"] - m["mean"], arrayminus=m["mean"] - m["lo"],
                     color=t["s1"], thickness=1.5, width=6),
        customdata=np.c_[m["wines"], m["lo"], m["hi"], m["z"]],
        hovertemplate=("<b>%{y:.4g}</b> mean (95% CI %{customdata[1]:.4g}–%{customdata[2]:.4g})<br>"
                       "%{customdata[3]:+.2f} SD from all wines · %{customdata[0]:,} wines<extra>Quality %{x}"
                       "</extra>")))
    style(fig, t, height=320)
    ref_line(fig, t, "y", overall, f"All wines {overall:.4g}", annotation_position="top left")
    fig.update_xaxes(title_text="Quality class", type="category")
    fig.update_yaxes(title_text=f"Mean {feature}")
    return fig


def profile_heatmap(p, t):
    M = p.pivot(index="feature", columns="quality", values="mean_z")
    order = M[8].abs().sort_values(ascending=False).index
    M = M.loc[order]
    n = p.groupby("quality")["n"].first()
    lo = p.pivot(index="feature", columns="quality", values="ci_low").loc[order]
    hi = p.pivot(index="feature", columns="quality", values="ci_high").loc[order]
    vmax = 1.0
    cols = [f"{c} (n={n[c]:,})" for c in M.columns]
    fig = go.Figure(go.Heatmap(
        z=M.to_numpy(), x=cols, y=list(order), zmin=-vmax, zmax=vmax, colorscale=diverging(t), xgap=2, ygap=2,
        customdata=np.dstack([lo.to_numpy(), hi.to_numpy()]),
        colorbar=dict(title=dict(text="SD", font=dict(color=t["ink2"])), thickness=10, outlinewidth=0,
                      tickfont=dict(color=t["ink2"])),
        hovertemplate=("<b>%{z:+.2f} SD</b> (95% CI %{customdata[0]:+.2f} to %{customdata[1]:+.2f})<br>%{y}, "
                       "quality %{x}<extra></extra>")))
    for i, f in enumerate(order):
        for j, c in enumerate(M.columns):
            v = M.loc[f, c]
            fig.add_annotation(x=j, y=i, text=f"{v:+.2f}", showarrow=False,
                               font=dict(size=11, color=heat_text_color(v, vmax, t)))
    style(fig, t, height=440)
    fig.update_layout(margin=dict(l=150, r=20, t=16, b=60))
    fig.update_xaxes(title_text="Quality class", showline=False, type="category")
    fig.update_yaxes(showgrid=False, autorange="reversed", type="category")
    return fig


def class_feature_mean_heatmap(means, z, t):
    features, classes = list(means.index), list(means.columns)
    zmax = max(1.0, float(np.abs(z.to_numpy()).max()))
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=[str(c) for c in classes], y=features, zmin=-zmax, zmax=zmax,
        colorscale=diverging(t), xgap=2, ygap=2, customdata=means.to_numpy(),
        colorbar=dict(title=dict(text="SD from feature mean", font=dict(color=t["ink2"])), thickness=10,
                      outlinewidth=0, tickfont=dict(color=t["ink2"])),
        hovertemplate=("<b>Mean %{customdata:.4g}</b><br>%{z:+.2f} SD from the feature mean<br>%{y}, "
                       "quality %{x}<extra></extra>")))
    for i, feature in enumerate(features):
        for j, quality in enumerate(classes):
            value = z.loc[feature, quality]
            fig.add_annotation(x=str(quality), y=feature, text=f"{means.loc[feature, quality]:.4g}",
                               showarrow=False,
                               font=dict(size=10, color=heat_text_color(value, zmax, t)))
    style(fig, t, height=440)
    fig.update_layout(margin=dict(l=150, r=20, t=16, b=55))
    fig.update_xaxes(title_text="Quality class", showline=False, type="category")
    fig.update_yaxes(title_text="Feature", showgrid=False, autorange="reversed", type="category")
    return fig


def boundary_heatmap(bf, order, t):
    pairs = list(dict.fromkeys(bf["boundary"]))
    A = bf.pivot(index="feature", columns="boundary", values="auc").loc[order, pairs]
    S = bf.pivot(index="feature", columns="boundary", values="significant").loc[order, pairs]
    lo = bf.pivot(index="feature", columns="boundary", values="ci_low").loc[order, pairs]
    hi = bf.pivot(index="feature", columns="boundary", values="ci_high").loc[order, pairs]
    vmax = 0.3
    fig = go.Figure(go.Heatmap(
        z=A.to_numpy() - 0.5, x=pairs, y=list(order), zmin=-vmax, zmax=vmax, colorscale=diverging(t), xgap=2,
        ygap=2, customdata=np.dstack([A.to_numpy(), lo.to_numpy(), hi.to_numpy()]),
        colorbar=dict(title=dict(text="AUC − 0.5", font=dict(color=t["ink2"])), thickness=10, outlinewidth=0,
                      tickfont=dict(color=t["ink2"])),
        hovertemplate=("<b>AUC %{customdata[0]:.3f}</b> (95% CI %{customdata[1]:.3f}–%{customdata[2]:.3f})<br>"
                       "%{y}, classes %{x}<extra></extra>")))
    for i, f in enumerate(order):
        for j, b in enumerate(pairs):
            v = A.loc[f, b] - 0.5
            fig.add_annotation(x=j, y=i, text=f"{A.loc[f, b]:.2f}" + ("*" if S.loc[f, b] else ""), showarrow=False,
                               font=dict(size=11, color=heat_text_color(v, vmax, t)))
    style(fig, t, height=440)
    fig.update_layout(margin=dict(l=150, r=20, t=16, b=60))
    fig.update_xaxes(title_text="Adjacent classes (lower|upper)", showline=False, type="category")
    fig.update_yaxes(showgrid=False, autorange="reversed", type="category")
    return fig


def boundary_models(bm, t):
    fig = go.Figure()
    for col, name, color in (("auc_all", "Pair model, all 11 features", t["s1"]),
                             ("auc_without_alcohol", "Pair model, without alcohol", t["s2"]),
                             ("auc_alcohol_only", "Pair model, alcohol only", t["s3"])):
        fig.add_trace(go.Bar(
            x=bm["boundary"], y=bm[col], name=name, marker=dict(color=color, cornerradius=3),
            hovertemplate="<b>AUC %{y:.3f}</b><br>classes %{x}<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(
        x=bm["boundary"], y=bm["auc_global_lgbm_reg"], name="Global lgbm_reg score", mode="markers",
        marker=dict(symbol="diamond", size=13, color=t["ink"], line=dict(color=t["surface"], width=2)),
        error_y=dict(type="data", symmetric=False, array=bm["global_ci_high"] - bm["auc_global_lgbm_reg"],
                     arrayminus=bm["auc_global_lgbm_reg"] - bm["global_ci_low"], color=t["ink"], thickness=1.5,
                     width=5),
        hovertemplate="<b>AUC %{y:.3f}</b> global model<br>classes %{x}<extra></extra>"))
    style(fig, t, height=400, legend=True)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, margin=dict(t=64), legend=dict(y=1.08))
    ref_line(fig, t, "y", 0.5, "0.5 = no separation", annotation_position="bottom right")
    fig.update_xaxes(title_text="Adjacent classes (lower|upper)", type="category",
                     ticktext=[f"{b}<br>n={a:,}+{c:,}" for b, a, c in zip(bm["boundary"], bm["n_lower"], bm["n_upper"])],
                     tickvals=list(bm["boundary"]))
    fig.update_yaxes(title_text="5-fold CV ROC AUC", range=[0.3, 0.85])
    return fig


def one_vs_rest(o, t):
    fig = go.Figure(go.Bar(
        x=o["quality"].astype(str), y=o["auc_all"], marker=dict(color=t["s1"], cornerradius=4),
        error_y=dict(type="data", symmetric=False, array=o["ci_high"] - o["auc_all"],
                     arrayminus=o["auc_all"] - o["ci_low"], color=t["ink2"], thickness=1.5, width=5),
        text=[f"{v:.2f}" for v in o["auc_all"]], textposition="inside", insidetextanchor="end",
        textfont=dict(color="#ffffff"),
        customdata=np.c_[o["n"], o["ci_low"], o["ci_high"], o["auc_alcohol_only"]],
        hovertemplate=("<b>AUC %{y:.3f}</b> (95% CI %{customdata[1]:.3f}–%{customdata[2]:.3f})<br>"
                       "alcohol only %{customdata[3]:.3f} · %{customdata[0]:,} wines<extra>Quality %{x} vs rest"
                       "</extra>")))
    style(fig, t, height=340)
    fig.update_layout(bargap=0.5)
    ref_line(fig, t, "y", 0.5, "0.5 = chance", annotation_position="top left", layer="above")
    fig.update_xaxes(title_text="Quality class vs all other wines", type="category")
    fig.update_yaxes(title_text="5-fold CV ROC AUC", range=[0.3, 0.9])
    return fig


def class_shap(cs, t):
    x = cs["quality"].astype(str)
    fig = go.Figure()
    for col, name, color in (("alcohol", "Alcohol", t["s1"]), ("other 10 features", "Other 10 features", t["s2"])):
        fig.add_trace(go.Bar(x=x, y=cs[col], name=name, marker=dict(color=color, cornerradius=3),
                             hovertemplate="<b>%{y:+.3f}</b> quality points<br>true class %{x}<extra>" + name
                                           + "</extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=cs["quality"] - cs["base"], mode="markers", name="Needed to reach the true class",
        marker=dict(symbol="line-ew", size=28, line=dict(color=t["ink"], width=2.5)),
        customdata=np.c_[cs["mean_prediction"]],
        hovertemplate=("<b>%{y:+.2f}</b> needed<br>mean prediction %{customdata[0]:.2f}<extra>true class %{x}"
                       "</extra>")))
    style(fig, t, height=380, legend=True)
    fig.update_layout(barmode="group", bargap=0.35, margin=dict(t=40))
    fig.update_xaxes(title_text="True quality class", type="category")
    fig.update_yaxes(title_text="Mean TreeSHAP (quality points)", zeroline=True, zerolinecolor=t["axis"],
                     zerolinewidth=1)
    return fig


def band_mix(bands, t):
    fig = go.Figure()
    cols = list(bands.columns)
    names = {c: (f"{c}% or more" if c == cols[-1] else f"{c}–{c}.9%") for c in cols}
    for c, color in zip(cols, t["ordinal"]):
        fig.add_trace(go.Bar(
            y=bands.index.astype(str), x=bands[c], orientation="h", name=names[c],
            marker=dict(color=color, line=dict(color=t["surface"], width=1)),
            hovertemplate="<b>%{x:.1f}%</b> of quality %{y} wines<extra>alcohol " + names[c] + "</extra>"))
    style(fig, t, height=340, legend=True)
    fig.update_layout(barmode="stack", bargap=0.35, margin=dict(t=40), legend_traceorder="normal")
    fig.update_xaxes(title_text="Share of the class's wines (%)", range=[0, 100], ticksuffix="%", showgrid=True,
                     gridcolor=t["grid"])
    fig.update_yaxes(title_text="Quality class", showgrid=False, type="category")
    return fig


# ------------------------------------------------------------------------------------------------ experiments
def rank_heatmap(ranks, measures, t):
    order = ranks.mean(axis=1).sort_values().index
    R = ranks.loc[order, list(measures)]
    steps = t["sequential"][::-1]  # rank 1 = the darkest step in light mode
    scale = [[i / (len(steps) - 1), c] for i, c in enumerate(steps)]
    fig = go.Figure(go.Heatmap(
        z=R.to_numpy(), x=list(measures.values()), y=list(order), zmin=1, zmax=len(order), colorscale=scale,
        xgap=2, ygap=2, showscale=False,
        hovertemplate="<b>rank %{z:.0f}</b> of 11<br>%{y}<br>by %{x}<extra></extra>"))
    light_is_low = t["surface"] == "#ffffff"
    for i, f in enumerate(order):
        for j, m in enumerate(measures):
            v = R.loc[f, m]
            dark = (v <= 4) if light_is_low else (v > 6)
            fig.add_annotation(x=j, y=i, text=f"{v:.0f}", showarrow=False,
                               font=dict(size=11, color="#ffffff" if dark else "#0b0b0b"))
    style(fig, t, height=420)
    fig.update_layout(margin=dict(l=150, r=20, t=16, b=90))
    fig.update_xaxes(showline=False, tickangle=-25, type="category")
    fig.update_yaxes(showgrid=False, autorange="reversed", type="category")
    return fig


def agreement_heatmap(a, measures, t):
    labels = [measures[m] for m in a.columns]
    z = a.to_numpy().copy()
    z[np.triu_indices_from(z)] = np.nan
    z = z[1:, :-1]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels[:-1], y=labels[1:], zmin=-1, zmax=1, colorscale=diverging(t), xgap=2, ygap=2,
        hoverongaps=False, colorbar=dict(title=dict(text="Kendall τ", font=dict(color=t["ink2"])), thickness=10,
                                         outlinewidth=0, tickfont=dict(color=t["ink2"])),
        hovertemplate="<b>τ = %{z:+.2f}</b><br>%{y} vs %{x}<extra></extra>"))
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]):
                fig.add_annotation(x=j, y=i, text=f"{z[i, j]:+.2f}", showarrow=False,
                                   font=dict(size=11, color=heat_text_color(z[i, j], 1, t)))
    style(fig, t, height=420)
    fig.update_layout(margin=dict(l=140, r=20, t=16, b=110))
    fig.update_xaxes(showline=False, tickangle=-30, type="category")
    fig.update_yaxes(showgrid=False, autorange="reversed", type="category")
    return fig


def alcohol_plateau(bins, pdp, t):
    mid = (bins["lo"] + bins["hi"]) / 2
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=mid, y=bins["mean_quality"], mode="markers", name="Data: mean quality per 0.5% bin",
        marker=dict(size=10, color=t["s1"], line=dict(color=t["surface"], width=2)),
        error_y=dict(type="data", symmetric=False, array=bins["ci_high"] - bins["mean_quality"],
                     arrayminus=bins["mean_quality"] - bins["ci_low"], color=t["s1"], thickness=1.5, width=5),
        customdata=np.c_[bins["n"], bins["lo"], bins["hi"], bins["ci_low"], bins["ci_high"]],
        hovertemplate=("<b>%{y:.2f}</b> (95% CI %{customdata[3]:.2f}–%{customdata[4]:.2f})<br>alcohol "
                       "%{customdata[1]:g}–%{customdata[2]:g}% · %{customdata[0]:,} wines<extra></extra>")))
    fig.add_trace(go.Scatter(
        x=pdp["alcohol"], y=pdp["partial_dependence"], mode="lines", name="Model: lgbm_reg partial dependence",
        line=dict(color=t["s2"], width=2, shape="hv"),
        hovertemplate="<b>%{y:.2f}</b> predicted at %{x:.1f}%<extra></extra>"))
    style(fig, t, height=400, legend=True)
    ref_line(fig, t, "x", 13, "13%: only 43 wines above", annotation_position="top left")
    fig.update_xaxes(title_text="Alcohol (% vol)", dtick=0.5)
    fig.update_yaxes(title_text="Quality")
    return fig


def interaction_pairs(pairs, t, top=12):
    show = pd.concat([pairs.head(top), pairs[pairs["acid_x_sugar"]]]).drop_duplicates(subset=["a", "b"])
    show = show.sort_values("mean_abs")
    names = [f"#{r} {a} × {b}" for r, a, b in zip(show["rank"], show["a"], show["b"])]
    fig = go.Figure(go.Bar(
        x=show["mean_abs"], y=names, orientation="h",
        marker=dict(color=[t["s2"] if s else t["s1"] for s in show["acid_x_sugar"]], cornerradius=3),
        customdata=np.c_[show["share_of_total_pct"]],
        hovertemplate="<b>%{x:.5f}</b> quality points (%{customdata[0]:.2f}% of the explanation)<br>%{y}"
                      "<extra></extra>"))
    style(fig, t, height=480)
    fig.update_layout(bargap=0.35, margin=dict(l=300, r=30))
    fig.update_xaxes(title_text="Mean |SHAP interaction value| (quality points)", showgrid=True,
                     gridcolor=t["grid"], rangemode="tozero")
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def acid_sugar_anova(an, t):
    ramp = [t["ordinal"][i] for i in (0, 1, 3, 4)]
    fig = go.Figure()
    for (col, name), color in zip((("r2_sugar_pct", "Sugar alone"), ("r2_acid_pct", "Acid alone"),
                                   ("r2_additive_pct", "Sugar + acid"),
                                   ("r2_interaction_pct", "Sugar × acid (5×5 grid)")), ramp):
        fig.add_trace(go.Bar(
            x=an["acid"], y=an[col], name=name, marker=dict(color=color, cornerradius=3),
            customdata=np.c_[an["p"]],
            hovertemplate="<b>%{y:.3f}%</b> of the variance<br>%{x}<br>interaction F-test p = %{customdata[0]:.2f}"
                          "<extra>" + name + "</extra>"))
    style(fig, t, height=380, legend=True)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, margin=dict(t=40))
    fig.update_xaxes(title_text="Acid measure (with residual sugar)", type="category")
    fig.update_yaxes(title_text="Variance explained after alcohol band (%)", ticksuffix="%", rangemode="tozero")
    return fig


def constrained_models(m, t):
    order = list(dict.fromkeys(m["variant"]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=m["vs_additive"], y=m["variant"], mode="markers", name="One seed",
        marker=dict(size=9, color=rgba(t["s1"], 0.55), line=dict(color=t["surface"], width=1)),
        customdata=np.c_[m["seed"], m["qwk"]],
        hovertemplate="<b>%{x:+.4f}</b> (QWK %{customdata[1]:.4f})<br>seed %{customdata[0]}<extra>%{y}</extra>"))
    mean = m.groupby("variant", sort=False)["vs_additive"].mean()
    fig.add_trace(go.Scatter(
        x=mean.to_numpy(), y=list(mean.index), mode="markers", name="Mean of 6 seeds",
        marker=dict(symbol="line-ns", size=20, line=dict(color=t["ink"], width=2.5)),
        hovertemplate="<b>%{x:+.4f}</b> mean<extra>%{y}</extra>"))
    style(fig, t, height=340, legend=True)
    fig.update_layout(margin=dict(l=260, r=30, t=40))
    fig.update_xaxes(title_text="Nested-CV QWK vs the fully additive LightGBM", showgrid=True, gridcolor=t["grid"],
                     zeroline=True, zerolinecolor=t["axis"], zerolinewidth=1.5)
    fig.update_yaxes(showgrid=False, type="category", categoryorder="array", categoryarray=order[::-1])
    return fig


LABEL_POS = {"reg_smote": "bottom right", "reg_cuts_balanced_acc": "bottom center", "ordinal_fh": "top right",
             "clf": "top left", "reg": "top center"}


def imbalance_tradeoff(s, t):
    colors = {"Unweighted model": t["s1"], "Reweighting / resampling": t["s2"], "Other decision rule": t["s3"]}
    fig = go.Figure()
    for kind, color in colors.items():
        d = s[s["kind"] == kind]
        fig.add_trace(go.Scatter(
            x=d["balanced_acc"], y=d["qwk"], mode="markers+text", name=kind, text=list(d.index),
            textposition=[LABEL_POS.get(v, "middle right") for v in d.index], textfont=dict(color=t["ink2"], size=11),
            marker=dict(size=12, color=color, line=dict(color=t["surface"], width=2)),
            customdata=np.c_[d["name"], d["recall_3_4"] * 100, d["recall_8"] * 100, d["qwk_vs_reg"]],
            hovertemplate=("<b>QWK %{y:.4f}</b> (%{customdata[3]:+.4f} vs baseline)<br>balanced accuracy %{x:.3f}"
                           "<br>recall 3–4 %{customdata[1]:.1f}% · recall 8 %{customdata[2]:.1f}%"
                           "<extra>%{customdata[0]}</extra>")))
    style(fig, t, height=440, legend=True)
    fig.update_layout(margin=dict(t=40, r=40))
    fig.update_xaxes(title_text="Balanced accuracy (mean recall of the 6 classes)", showgrid=True,
                     gridcolor=t["grid"])
    fig.update_yaxes(title_text="Nested-CV QWK (mean of 3 seeds)")
    return fig


def recall_heatmap(r, names, t):
    labels = [names.get(v, v) for v in r.index]
    z = 100 * r.to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in r.columns], y=labels, zmin=0, zmax=100, colorscale=sequential(t), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Recall", font=dict(color=t["ink2"])), thickness=10, outlinewidth=0,
                      tickfont=dict(color=t["ink2"]), ticksuffix="%"),
        hovertemplate="<b>%{z:.1f}%</b> of true %{x} predicted correctly<br>%{y}<extra></extra>"))
    dark_fill = (lambda v: v >= 25) if t["surface"] == "#ffffff" else (lambda v: v < 60)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            fig.add_annotation(x=j, y=i, text=f"{z[i, j]:.0f}", showarrow=False,
                               font=dict(size=11, color="#ffffff" if dark_fill(z[i, j]) else "#0b0b0b"))
    style(fig, t, height=440)
    fig.update_layout(margin=dict(l=270, r=20, t=16))
    fig.update_xaxes(title_text="True quality class", showline=False, type="category")
    fig.update_yaxes(showgrid=False, autorange="reversed", type="category")
    return fig


def loss_strip(runs, names, ref, t):
    order = list(dict.fromkeys(runs["loss"]))
    labels = {k: names.get(k, k) for k in order}
    fig = go.Figure()
    for col, name, color in (("qwk_cuts", "With QWK-fitted cut points", t["s1"]),
                             ("qwk_direct", "The loss's own decision (no cut points)", t["s2"])):
        fig.add_trace(go.Scatter(
            x=runs[col], y=runs["loss"].map(labels), mode="markers", name=name,
            marker=dict(size=9, color=rgba(color, 0.7), line=dict(color=t["surface"], width=1)),
            customdata=np.c_[runs["seed"]],
            hovertemplate="<b>%{x:.4f}</b><br>seed %{customdata[0]}<extra>%{y}</extra>"))
    style(fig, t, height=380, legend=True)
    fig.update_layout(margin=dict(l=210, r=30, t=40))
    ref_line(fig, t, "x", ref, f"lgbm_reg {ref:.4f}", annotation_position="bottom left")
    fig.update_xaxes(title_text="Nested-CV QWK (one dot per seed, 10 seeds)", showgrid=True, gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False, type="category", categoryorder="array",
                     categoryarray=[labels[k] for k in order][::-1])
    return fig


def seed_strip(runs, cat, value, t, xtitle, ref=None, ref_label=None):
    """One dot per seed and a mean tick per category (E23, E24). Categories keep their order in `runs`."""
    order = list(dict.fromkeys(runs[cat]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=runs[value], y=runs[cat], mode="markers", name="One seed",
        marker=dict(size=9, color=rgba(t["s1"], 0.55), line=dict(color=t["surface"], width=1)),
        customdata=np.c_[runs["seed"]],
        hovertemplate="<b>%{x:.4f}</b><br>seed %{customdata[0]}<extra>%{y}</extra>"))
    mean = runs.groupby(cat, sort=False)[value].mean()
    fig.add_trace(go.Scatter(
        x=mean.to_numpy(), y=list(mean.index), mode="markers", name=f"Mean of {runs['seed'].nunique()} seeds",
        marker=dict(symbol="line-ns", size=20, line=dict(color=t["ink"], width=2.5)),
        hovertemplate="<b>%{x:.4f}</b> mean<extra>%{y}</extra>"))
    style(fig, t, height=max(260, 70 * len(order) + 120), legend=True)
    fig.update_layout(margin=dict(l=300, r=30, t=40))
    if ref is not None:
        ref_line(fig, t, "x", ref, ref_label, annotation_position="bottom left")
    fig.update_xaxes(title_text=xtitle, showgrid=True, gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False, type="category", categoryorder="array", categoryarray=order[::-1])
    return fig


def paired_dots(df, label, a, b, names, t, xtitle, ref=None, height=None):
    """Dumbbell: two values per row joined by a line (E22 UCI vs competition, E26 tree vs LightGBM per fold)."""
    rows = list(df[label])
    fig = go.Figure()
    for i, r in enumerate(df.itertuples(index=False)):
        fig.add_trace(go.Scatter(x=[getattr(r, a), getattr(r, b)], y=[rows[i]] * 2, mode="lines",
                                 line=dict(color=t["axis"], width=2), showlegend=False, hoverinfo="skip"))
    for col_name, name, color in ((a, names[0], t["s1"]), (b, names[1], t["s2"])):
        fig.add_trace(go.Scatter(
            x=df[col_name], y=rows, mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(color=t["surface"], width=1.5)),
            hovertemplate="<b>%{x:.4f}</b><br>%{y}<extra>" + name + "</extra>"))
    style(fig, t, height=height or max(300, 30 * len(rows) + 120), legend=True)
    fig.update_layout(margin=dict(l=170, r=30, t=40))
    if ref is not None:
        ref_line(fig, t, "x", ref, "")
    fig.update_xaxes(title_text=xtitle, showgrid=True, gridcolor=t["grid"])
    fig.update_yaxes(showgrid=False, type="category", categoryorder="array", categoryarray=rows[::-1])
    return fig


def class5_bars(tab, t):
    """E25: share of each true class that the binary model labels 5, as 100% stacked bars."""
    y = [str(q) for q in tab["actual_quality"]]
    fig = go.Figure()
    for col_name, cnt, name, color in (("predicted_5_pct", "predicted_5_count", "Predicted 5", t["s1"]),
                                       ("predicted_not_5_pct", "predicted_not_5_count", "Predicted not 5",
                                        t["muted"])):
        fig.add_trace(go.Bar(
            x=tab[col_name], y=y, orientation="h", name=name, marker=dict(color=color),
            text=[f"{v:.0f}%" for v in tab[col_name]], textposition="inside", insidetextanchor="middle",
            customdata=np.c_[tab[cnt], tab["n"]],
            hovertemplate=("<b>%{x:.1f}%</b> of true class %{y}<br>%{customdata[0]:,} of %{customdata[1]:,} wines"
                           "<extra>" + name + "</extra>")))
    style(fig, t, height=340, legend=True)
    fig.update_layout(barmode="stack", margin=dict(l=70, r=30, t=40), legend_traceorder="normal")
    fig.update_xaxes(title_text="% of the true class", range=[0, 100], ticksuffix="%", showgrid=True,
                     gridcolor=t["grid"])
    fig.update_yaxes(title_text="True quality class", type="category", autorange="reversed", showgrid=False)
    return fig


def face_alcohol(dep, t):
    """E27: FACE contribution of alcohol (incl. the step inputs) against alcohol, one dot per wine."""
    fig = go.Figure(go.Scattergl(
        x=dep["alcohol"], y=dep["face_alcohol"], mode="markers", name="One wine",
        marker=dict(size=5, color=rgba(t["s1"], 0.35)),
        customdata=np.c_[dep["net_output"], dep["quality"]],
        hovertemplate=("Alcohol %{x:.2f}%: <b>%{y:+.3f}</b> quality points<br>network output %{customdata[0]:.2f}, "
                       "true class %{customdata[1]}<extra></extra>")))
    for cut in (10, 11, 12):
        ref_line(fig, t, "x", cut, f"{cut}%")
    style(fig, t, height=380)
    fig.update_xaxes(title_text="Alcohol (%)", showgrid=True, gridcolor=t["grid"],
                     range=[dep["alcohol"].min() - 0.2, dep["alcohol"].max() + 0.2])
    fig.update_yaxes(title_text="Alcohol's FACE contribution", zeroline=True,
                     zerolinecolor=t["axis"])
    return fig


def face_local(local, features, t):
    """E27: one panel per explained wine; bars = FACE contributions, sorted by size."""
    fig = make_subplots(rows=1, cols=len(local), horizontal_spacing=0.17, subplot_titles=[
        f"Predicted {int(r['predicted_class'])} (true class {int(r['true_class'])})<br>output {r['net_output']:.2f} = "
        f"{r['intercept']:.2f} {sum(r[f'face: {f}'] for f in features):+.2f}" for _, r in local.iterrows()])
    # one x scale for every panel, so bar lengths compare across wines
    vmax = max(abs(r[f"face: {f}"]) for _, r in local.iterrows() for f in features)
    vmin = min(0.0, min(r[f"face: {f}"] for _, r in local.iterrows() for f in features))
    for i, (_, r) in enumerate(local.iterrows(), start=1):
        vals = np.array([r[f"face: {f}"] for f in features])
        o = np.argsort(np.abs(vals))
        fig.add_trace(go.Bar(
            x=vals[o], y=[f"{features[j]} = {r[features[j]]:.3g}" for j in o], orientation="h", showlegend=False,
            marker=dict(color=[t["pos"] if v >= 0 else t["neg"] for v in vals[o]]),
            hovertemplate="%{y}: <b>%{x:+.3f}</b> quality points<extra></extra>"), row=1, col=i)
    style(fig, t, height=440)
    fig.update_layout(margin=dict(l=160, r=30, t=70))
    fig.update_annotations(font=dict(size=12, color=t["ink"]))
    fig.update_xaxes(title_text="FACE contribution", showgrid=True, gridcolor=t["grid"], zeroline=True,
                     zerolinecolor=t["axis"], range=[vmin - 0.05 * vmax, 1.08 * vmax])
    fig.update_yaxes(showgrid=False, type="category", tickfont=dict(size=10))
    return fig
