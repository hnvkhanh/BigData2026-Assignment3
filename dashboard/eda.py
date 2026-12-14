"""The numbers behind the EDA dashboard: plain pandas / scipy, no plotting.

Every function is cached: the data never changes while the app runs, so each view is computed once.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import FEATURES, TARGET, load_data  # noqa: E402

CLASSES = [3, 4, 5, 6, 7, 8]
# Classes 3 and 4 are 3.6% of train together. Merging them gives the class-mix chart 5 colour steps, the most a
# one-hue ramp can hold while neighbouring steps stay distinguishable.
GROUPS = ["3–4", "5", "6", "7", "8"]
MIN_BIN = 30    # fewer wines than this and a bin's mean quality is too noisy to plot (sd of quality is about 0.8)
MIN_CELL = 20   # the same floor for the cells of the 2-D view
Z = 1.96


@lru_cache(maxsize=1)
def frames():
    """(train, test) as loaded by src/common.py (quality cast to int)."""
    return load_data()


def class_group(q):
    q = np.asarray(q)
    return np.where(q <= 4, GROUPS[0], q.astype(str))


# ------------------------------------------------------------------------------------------------ overview
@lru_cache(maxsize=1)
def kpis():
    train, test = frames()
    return {
        "train": len(train),
        "test": len(test),
        "features": len(FEATURES),
        "classes": f"{train[TARGET].min()}–{train[TARGET].max()}",
        "mean_quality": float(train[TARGET].mean()),
        "missing": int(train.isna().sum().sum() + test.isna().sum().sum()),
    }


@lru_cache(maxsize=1)
def class_counts():
    train, _ = frames()
    n = train[TARGET].value_counts().reindex(CLASSES, fill_value=0)
    return pd.DataFrame({"quality": CLASSES, "wines": n.to_numpy(), "share": n.to_numpy() / n.sum()})


@lru_cache(maxsize=4)
def target_correlation(method="spearman"):
    """Correlation of each feature with quality, with a 95% Fisher-z interval, sorted low to high."""
    train, _ = frames()
    r = train[FEATURES].corrwith(train[TARGET], method=method)
    # Spearman's rho has a slightly wider sampling distribution than Pearson's r (Fieller et al., 1957)
    se = np.sqrt((1.06 if method == "spearman" else 1.0) / (len(train) - 3))
    z = np.arctanh(r)
    out = pd.DataFrame({"feature": FEATURES, "r": r.to_numpy(),
                        "lo": np.tanh(z - Z * se).to_numpy(), "hi": np.tanh(z + Z * se).to_numpy()})
    return out.sort_values("r").reset_index(drop=True)


@lru_cache(maxsize=1)
def summary_table():
    train, _ = frames()
    rho = train[FEATURES].corrwith(train[TARGET], method="spearman")
    rows = []
    for f in FEATURES:
        s = train[f]
        rows.append({"feature": f, "mean": s.mean(), "sd": s.std(), "min": s.min(), "p25": s.quantile(0.25),
                     "median": s.median(), "p75": s.quantile(0.75), "max": s.max(), "skew": s.skew(),
                     "unique": s.nunique(), "rho_quality": rho[f]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ binning
def grid_step(values):
    """The spacing of the grid the values sit on (0.1 for alcohol, 1 for free SO2, ...).

    The data is synthetic and keeps the rounding of the original measurements, so a bin width that is not a
    multiple of this step would alias: some bins catch two grid values, their neighbours one."""
    u = np.unique(np.round(np.asarray(values, dtype=float), 6))
    d = np.round(np.diff(u), 6)
    d = d[d > 0]
    if len(d) == 0:
        return 1.0
    vals, counts = np.unique(d, return_counts=True)
    return float(vals[counts.argmax()])


def bin_edges(values, bins, clip):
    """About `bins` equal-width bins whose width is a multiple of the grid step and whose edges fall halfway
    between grid points. With clip, the range is the 1st-99th percentile of train."""
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values, [0.01, 0.99]) if clip else (values.min(), values.max())
    g = grid_step(values)
    width = g * max(1.0, np.ceil((hi - lo) / bins / g - 1e-9))
    start = np.floor(lo / g + 1e-9) * g - g / 2
    n = int(np.ceil((hi + g / 2 - start) / width - 1e-9))
    return start + width * np.arange(n + 1)


def _bin_index(x, edges):
    idx = np.searchsorted(edges, x, side="right") - 1
    inside = (idx >= 0) & (idx < len(edges) - 1)
    return idx, inside


# ------------------------------------------------------------------------------------------------ one feature
@lru_cache(maxsize=256)
def density(feature, bins, clip):
    """Share of train and of test wines in each bin (percent of all wines, so clipped tails are not hidden)."""
    train, test = frames()
    edges = bin_edges(train[feature], bins, clip)
    tr, _ = np.histogram(train[feature], edges)
    te, _ = np.histogram(test[feature], edges)
    return pd.DataFrame({"left": edges[:-1], "right": edges[1:], "center": (edges[:-1] + edges[1:]) / 2,
                         "train_pct": 100 * tr / len(train), "test_pct": 100 * te / len(test)})


@lru_cache(maxsize=32)
def class_stats(feature):
    """Box-plot statistics of a feature for each quality class (whiskers at 1.5 IQR)."""
    train, _ = frames()
    rows = []
    for c in CLASSES:
        s = train.loc[train[TARGET] == c, feature]
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        rows.append({"quality": c, "wines": len(s), "mean": s.mean(), "q1": q1, "median": med, "q3": q3,
                     "lowerfence": s[s >= q1 - 1.5 * iqr].min(), "upperfence": s[s <= q3 + 1.5 * iqr].max()})
    return pd.DataFrame(rows)


@lru_cache(maxsize=256)
def binned_quality(feature, bins, clip):
    """Per bin: wines, mean quality with a 95% interval, and the share of each class group.

    Returns (table, wines outside the binned range)."""
    train, _ = frames()
    x, y = train[feature].to_numpy(), train[TARGET].to_numpy()
    edges = bin_edges(x, bins, clip)
    idx, inside = _bin_index(x, edges)
    df = pd.DataFrame({"bin": idx[inside], "q": y[inside], "g": class_group(y[inside])})
    agg = df.groupby("bin")["q"].agg(["size", "mean", "std"])
    se = agg["std"].fillna(0) / np.sqrt(agg["size"])
    shares = pd.crosstab(df["bin"], df["g"], normalize="index").reindex(columns=GROUPS, fill_value=0.0)
    b = agg.index.to_numpy()
    out = pd.DataFrame({"left": edges[b], "right": edges[b + 1], "center": (edges[b] + edges[b + 1]) / 2,
                        "wines": agg["size"].to_numpy(), "mean": agg["mean"].to_numpy(),
                        "lo": (agg["mean"] - Z * se).to_numpy(), "hi": (agg["mean"] + Z * se).to_numpy()})
    for g in GROUPS:
        out[g] = shares.loc[b, g].to_numpy()
    out["enough"] = out["wines"] >= MIN_BIN
    return out, int((~inside).sum())


# ------------------------------------------------------------------------------------------------ correlations
@lru_cache(maxsize=4)
def correlation_matrix(method="spearman"):
    train, _ = frames()
    return train[FEATURES + [TARGET]].corr(method=method)


@lru_cache(maxsize=4)
def top_pairs(method="spearman", k=10):
    m = correlation_matrix(method)
    rows = [{"feature A": a, "feature B": b, "r": m.loc[a, b]}
            for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]]
    out = pd.DataFrame(rows)
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


@lru_cache(maxsize=256)
def bivariate(fx, fy, bins, clip):
    """Mean quality and wine count on a 2-D grid of (fx, fy). Cells with fewer than MIN_CELL wines are NaN."""
    train, _ = frames()
    ex, ey = bin_edges(train[fx], bins, clip), bin_edges(train[fy], bins, clip)
    ix, okx = _bin_index(train[fx].to_numpy(), ex)
    iy, oky = _bin_index(train[fy].to_numpy(), ey)
    ok = okx & oky
    nx, ny = len(ex) - 1, len(ey) - 1
    flat = iy[ok] * nx + ix[ok]
    count = np.bincount(flat, minlength=nx * ny).reshape(ny, nx)
    total = np.bincount(flat, weights=train[TARGET].to_numpy()[ok], minlength=nx * ny).reshape(ny, nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count >= MIN_CELL, total / count, np.nan)
    return {"x": (ex[:-1] + ex[1:]) / 2, "y": (ey[:-1] + ey[1:]) / 2, "ex": ex, "ey": ey,
            "mean": mean, "count": count, "overall": float(train[TARGET].mean()),
            "shown": int(count[count >= MIN_CELL].sum()), "total": len(train)}


# ------------------------------------------------------------------------------------------------ alcohol
@lru_cache(maxsize=1)
def alcohol_profile():
    """Mean quality at each distinct alcohol value (the values sit on a 0.1 % grid)."""
    train, _ = frames()
    a = train["alcohol"].round(2)
    agg = train.groupby(a)[TARGET].agg(["size", "mean", "std"])
    se = agg["std"].fillna(0) / np.sqrt(agg["size"])
    out = pd.DataFrame({"alcohol": agg.index.to_numpy(), "wines": agg["size"].to_numpy(),
                        "mean": agg["mean"].to_numpy(), "lo": (agg["mean"] - Z * se).to_numpy(),
                        "hi": (agg["mean"] + Z * se).to_numpy()})
    out["enough"] = out["wines"] >= MIN_BIN
    return out


@lru_cache(maxsize=1)
def alcohol_bands():
    """Wines and quality per whole-number alcohol band (9 = [9, 10) %)."""
    train, _ = frames()
    band = np.floor(train["alcohol"] + 1e-9).astype(int)
    q = train[TARGET]
    out = pd.DataFrame({"wines": q.groupby(band).size(), "mean": q.groupby(band).mean(),
                        "share_7plus": (q >= 7).groupby(band).mean(), "share_4minus": (q <= 4).groupby(band).mean()})
    out.index.name = "band"
    out = out.reset_index()
    out["enough"] = out["wines"] >= MIN_BIN
    return out


@lru_cache(maxsize=1)
def alcohol_jumps(window=0.2):
    """Mean quality just above minus just below each threshold, for whole and half-number thresholds."""
    train, _ = frames()
    a, q = train["alcohol"].to_numpy(), train[TARGET].to_numpy()
    eps = 1e-9
    rows = []
    for t in np.arange(9.5, 12.51, 0.5):
        below = q[(a >= t - window - eps) & (a < t - eps)]
        above = q[(a >= t - eps) & (a < t + window - eps)]
        jump = above.mean() - below.mean()
        se = np.sqrt(below.var(ddof=1) / len(below) + above.var(ddof=1) / len(above))
        rows.append({"threshold": float(t), "whole": float(t).is_integer(), "below_mean": below.mean(),
                     "above_mean": above.mean(), "jump": jump, "lo": jump - Z * se, "hi": jump + Z * se,
                     "wines_below": len(below), "wines_above": len(above)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ data quality
@lru_cache(maxsize=1)
def drift():
    """Two-sample Kolmogorov-Smirnov test of train vs test for each feature."""
    train, test = frames()
    rows = []
    for f in FEATURES:
        ks = stats.ks_2samp(train[f], test[f])
        pooled = np.sqrt((train[f].var() + test[f].var()) / 2)
        rows.append({"feature": f, "ks": ks.statistic, "p": ks.pvalue, "train_mean": train[f].mean(),
                     "test_mean": test[f].mean(), "smd": (test[f].mean() - train[f].mean()) / pooled})
    out = pd.DataFrame(rows).sort_values("ks").reset_index(drop=True)
    n, m = len(train), len(test)
    return out, float(1.358 * np.sqrt((n + m) / (n * m)))  # 5% critical value of the KS statistic


@lru_cache(maxsize=1)
def adversarial_auc():
    """Cross-validated AUC of a model that tries to tell test wines from train wines (0.5 = indistinguishable)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    train, test = frames()
    X = pd.concat([train[FEATURES], test[FEATURES]], ignore_index=True)
    y = np.r_[np.zeros(len(train)), np.ones(len(test))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


@lru_cache(maxsize=1)
def overlap():
    train, test = frames()
    seen = test.merge(train[FEATURES].drop_duplicates(), on=FEATURES, how="inner")
    return {"dup_train": int(train.duplicated(FEATURES).sum()), "dup_test": int(test.duplicated(FEATURES).sum()),
            "test_in_train": len(seen)}


@lru_cache(maxsize=1)
def quality_table():
    train, test = frames()
    rows = []
    for f in FEATURES:
        s, t = train[f], test[f]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        top = s.round(6).value_counts()
        rows.append({"feature": f, "missing": int(s.isna().sum() + t.isna().sum()), "unique_train": s.nunique(),
                     "unique_test": t.nunique(), "grid_step": grid_step(s), "top_value": top.index[0],
                     "top_share": top.iloc[0] / len(s),
                     "outliers": ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean(),
                     "test_outside_train": int(((t < s.min()) | (t > s.max())).sum())})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def all_densities(bins=30):
    return {f: density(f, bins, True) for f in FEATURES}


# ------------------------------------------------------------------------------------------------ by class
@lru_cache(maxsize=256)
def class_density(feature, bins, clip):
    """Share of each class group's wines in each bin (percent *within the group*, so the 87 class-3 wines and the
    6,307 class-5 wines are on the same scale), plus the share of all wines as the reference."""
    train, _ = frames()
    x = train[feature].to_numpy()
    g = class_group(train[TARGET].to_numpy())
    edges = bin_edges(x, bins, clip)
    out = pd.DataFrame({"left": edges[:-1], "right": edges[1:], "center": (edges[:-1] + edges[1:]) / 2})
    out["all"] = 100 * np.histogram(x, edges)[0] / len(x)
    for grp in GROUPS:
        xs = x[g == grp]
        out[grp] = 100 * np.histogram(xs, edges)[0] / len(xs)
    return out


@lru_cache(maxsize=32)
def class_means(feature):
    """Per quality class: wines, mean with a 95% interval, median, and the mean in SD units of all wines."""
    train, _ = frames()
    x, y = train[feature], train[TARGET]
    rows = []
    for c in CLASSES:
        v = x[y == c]
        se = v.std() / np.sqrt(len(v))
        rows.append(dict(quality=c, wines=len(v), mean=v.mean(), lo=v.mean() - Z * se, hi=v.mean() + Z * se,
                         median=v.median(), z=(v.mean() - x.mean()) / x.std()))
    return pd.DataFrame(rows), float(x.mean())


@lru_cache(maxsize=1)
def class_feature_means():
    """Raw feature means by quality class and the corresponding mean differences in feature SD units."""
    train, _ = frames()
    means = train.groupby(TARGET)[FEATURES].mean().T.reindex(columns=CLASSES)
    z = means.subtract(train[FEATURES].mean(), axis=0).divide(train[FEATURES].std(), axis=0)
    return means, z
