"""E35: linear and polynomial regression on alcohol alone.

    quality = b0 + b1 * alcohol + b2 * alcohol^2 + ... + bd * alcohol^d,   d = 1 (plain linear) .. 5

Least squares on standardised alcohol (so the powers are well conditioned). Same nested protocol as E34
(src/alcohol_tree.py): outer StratifiedKFold(5, seed 2026); the QWK cut points are fitted on 4-fold inner OOF scores
of each outer training set; paired with the depth-3 alcohol tree (min leaf 100, the E34 final setting) on the same
splits. `poly (degree nested)` picks the degree on the inner OOF QWK of each outer training set.

A note on degree 1: QWK only sees the order of the predictions, and a line in alcohol keeps alcohol's order, so the
plain linear model is "cut alcohol at 5 values". Its cut points can sit at 10, 11 and 12 % anyway; what it cannot do
is the dip above about 12.7 % (E15, E34), or unequal steps.

Usage:  .venv/Scripts/python src/alcohol_linear.py [--overwrite]
Writes results/alcohol_linear_{cv,summary,coefs}.csv, figures/alcohol_linear.png and submissions/alcohol_linear.csv
(the best fixed degree by nested CV, refitted on all of train).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_tree import inner_oof  # noqa: E402
from common import ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, load_data, qwk, write_submission  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
DEGREES = [1, 2, 3, 4, 5]
BLUE, BLUE_DARK, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#191919", "#666666", "#e7e7e7"
LINE_COLOURS = {1: "#dc3c3d", 2: "#e8a33d", 3: "#2a9d8f", 4: "#7b5ea7", 5: "#999999"}


def poly(d):
    return make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), LinearRegression())


def tree():
    return DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)


def fit_predict(factory, X, y, tr, va, labels, seed):
    """Cut points from inner OOF scores, model refitted on the whole outer training set."""
    Xtr = X.iloc[tr].reset_index(drop=True)
    s = inner_oof(Xtr, y[tr], factory, seed)
    thr = fit_thresholds(y[tr], s, labels)
    inner_q = qwk(y[tr], apply_thresholds(s, thr, labels))
    return apply_thresholds(factory().fit(Xtr, y[tr]).predict(X.iloc[va]), thr, labels), inner_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/alcohol_linear.csv")
    args = ap.parse_args()
    train, test = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    names = [f"poly{d}" for d in DEGREES] + ["poly (degree nested)", "tree depth 3"]
    preds = {n: np.zeros(len(y), dtype=int) for n in names}
    rows = []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y), start=1):
        seed, row = 2026 + fold, dict(fold=fold)
        inner = {}
        for d in DEGREES:
            p, inner[d] = fit_predict(lambda d=d: poly(d), X, y, tr, va, labels, seed)
            preds[f"poly{d}"][va] = p
        best = max(DEGREES, key=lambda d: (inner[d], -d))
        preds["poly (degree nested)"][va] = preds[f"poly{best}"][va]
        row["nested_degree"] = best
        preds["tree depth 3"][va] = fit_predict(tree, X, y, tr, va, labels, seed)[0]
        for n in names:
            row[n] = qwk(y[va], preds[n][va])
        rows.append(row)
        print(f"fold {fold}: " + ", ".join(f"{n} {row[n]:.4f}" for n in names) + f"  (nested degree {best})")

    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "alcohol_linear_cv.csv", index=False, float_format="%.6f")
    ref = cv["tree depth 3"]
    summ = pd.DataFrame([dict(method=n, qwk_mean=cv[n].mean(), qwk_sd=cv[n].std(ddof=0),
                              minus_tree=(cv[n] - ref).mean(), minus_tree_sd=(cv[n] - ref).std(ddof=0),
                              folds_better_than_tree=int((cv[n] > ref).sum()),
                              recall_6=(preds[n][y == 6] == 6).mean(), recall_8=(preds[n][y == 8] == 8).mean(),
                              predicts=" ".join(map(str, np.unique(preds[n])))) for n in names])
    summ.to_csv(RESULTS / "alcohol_linear_summary.csv", index=False, float_format="%.6f")
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # coefficients on raw alcohol (refit on all of train, without scaling, for readability)
    a = train["alcohol"].to_numpy()
    coefs = []
    for d in DEGREES:
        c = np.polyfit(a - 10, y, d)[::-1]  # centred at 10 % so the intercept is the quality at 10 %
        coefs.append(dict(degree=d, **{f"b{k}": v for k, v in enumerate(c)}))
    coefs = pd.DataFrame(coefs)
    coefs.to_csv(RESULTS / "alcohol_linear_coefs.csv", index=False, float_format="%.6f")
    print("\ncoefficients on (alcohol - 10), fitted on all of train:")
    print(coefs.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best_d = int(summ.iloc[:len(DEGREES)].sort_values(["qwk_mean"], ascending=False).method.iloc[0][4:])
    model = poly(best_d).fit(X, y)
    s = inner_oof(X, y, lambda: poly(best_d), 42)
    thr = fit_thresholds(y, s, labels)
    print(f"\nfinal model: degree {best_d}; cut points {np.round(thr, 3)}")
    grid = pd.DataFrame({"alcohol": np.round(np.arange(9.0, 14.01, 0.05), 2)})
    cls = apply_thresholds(model.predict(grid), thr, labels)
    change = np.r_[True, cls[1:] != cls[:-1]]
    print("predicted class by alcohol: " + ", ".join(f">= {g:.2f}: {c}" for g, c in zip(grid.alcohol[change], cls[change])))
    test_pred = apply_thresholds(model.predict(test[["alcohol"]]), thr, labels)
    if (SUBMISSIONS / "alcohol_linear.csv").exists() and not args.overwrite:
        print("submissions/alcohol_linear.csv exists, not overwriting (use --overwrite)")
    else:
        write_submission(test[ID], test_pred, "alcohol_linear")
        print(f"wrote submissions/alcohol_linear.csv; test class counts "
              f"{pd.Series(test_pred).value_counts().sort_index().to_dict()}")

    # figure: raw means per 0.1 % and each fitted curve
    fig, ax = plt.subplots(figsize=(9, 4.6))
    g = pd.DataFrame(dict(b=np.round(a, 1), y=y)).groupby("b").y.agg(["mean", "size"])
    g = g[g["size"] >= 30]
    ax.scatter(g.index, g["mean"], s=np.clip(g["size"] / 15, 6, 80), color=BLUE, alpha=0.45, linewidths=0,
               label="mean quality per 0.1% alcohol (size = wines)")
    xs = pd.DataFrame({"alcohol": np.linspace(a.min(), a.max(), 600)})
    for d in DEGREES:
        q = summ.loc[summ.method == f"poly{d}", "qwk_mean"].iloc[0]
        ax.plot(xs.alcohol, poly(d).fit(X, y).predict(xs), color=LINE_COLOURS[d], linewidth=1.8,
                label=f"degree {d}  (nested-CV QWK {q:.4f})")
    xt = tree().fit(X, y)
    ax.step(xs.alcohol, xt.predict(xs), where="post", color=BLUE_DARK, linewidth=1.4, linestyle="--",
            label=f"depth-3 tree  ({summ.loc[summ.method == 'tree depth 3', 'qwk_mean'].iloc[0]:.4f})")
    ax.set_xlabel("alcohol (%)")
    ax.set_ylabel("quality")
    ax.set_ylim(4.9, 7.1)
    ax.set_title("Polynomial regression on alcohol only vs the depth-3 alcohol tree", loc="left", fontsize=10.5,
                 color=TEXT)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_linear.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
