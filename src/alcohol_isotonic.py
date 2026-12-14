"""E36: isotonic regression on alcohol alone.

Isotonic regression fits the least-squares non-decreasing step function of alcohol: it finds the steps itself (pool
adjacent violators), with no depth, degree or step positions to choose. It cannot go down again, so the dip above
about 12.7 % (E15, E34) is flattened. `out_of_bounds="clip"` holds the end values for test alcohol outside the training
range.

Same nested protocol as E34/E35: outer StratifiedKFold(5, seed 2026), QWK cut points fitted on 4-fold inner OOF
scores of each outer training set, paired on the same splits with the depth-3 alcohol tree (E34) and the linear and
cubic regressions on alcohol (E35).

Usage:  .venv/Scripts/python src/alcohol_isotonic.py [--overwrite]
Writes results/alcohol_isotonic_{cv,summary,steps}.csv, figures/alcohol_isotonic.png and submissions/alcohol_isotonic.csv.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_linear import fit_predict, poly, tree  # noqa: E402
from alcohol_tree import inner_oof  # noqa: E402
from common import ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, load_data, qwk, write_submission  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BLUE, BLUE_DARK, RED, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#dc3c3d", "#191919", "#666666", "#e7e7e7"


class Isotonic(BaseEstimator, RegressorMixin):
    """IsotonicRegression on the single `alcohol` column of a DataFrame."""

    def fit(self, X, y):
        self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(np.ravel(X["alcohol"]), y)
        return self

    def predict(self, X):
        return self.iso_.predict(np.ravel(X["alcohol"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="replace submissions/alcohol_isotonic.csv")
    args = ap.parse_args()
    train, test = load_data()
    X, y = train[["alcohol"]], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    models = {"isotonic": Isotonic, "tree depth 3": tree, "linear": lambda: poly(1), "cubic": lambda: poly(3)}
    preds = {n: np.zeros(len(y), dtype=int) for n in models}
    rows = []
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y), start=1):
        row = dict(fold=fold)
        for n, f in models.items():
            preds[n][va] = fit_predict(f, X, y, tr, va, labels, 2026 + fold)[0]
            row[n] = qwk(y[va], preds[n][va])
        rows.append(row)
        print(f"fold {fold}: " + ", ".join(f"{n} {row[n]:.4f}" for n in models))
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "alcohol_isotonic_cv.csv", index=False, float_format="%.6f")
    ref = cv["tree depth 3"]
    summ = pd.DataFrame([dict(method=n, qwk_mean=cv[n].mean(), qwk_sd=cv[n].std(ddof=0),
                              minus_tree=(cv[n] - ref).mean(), minus_tree_sd=(cv[n] - ref).std(ddof=0),
                              folds_better_than_tree=int((cv[n] > ref).sum()),
                              recall_6=(preds[n][y == 6] == 6).mean(), recall_8=(preds[n][y == 8] == 8).mean(),
                              predicts=" ".join(map(str, np.unique(preds[n])))) for n in models])
    summ.to_csv(RESULTS / "alcohol_isotonic_summary.csv", index=False, float_format="%.6f")
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # final isotonic fit on all of train: its steps and the class each step maps to
    model = Isotonic().fit(X, y)
    thr = fit_thresholds(y, inner_oof(X, y, Isotonic, 42), labels)
    vals = np.sort(train["alcohol"].unique())
    fit = model.predict(pd.DataFrame({"alcohol": vals}))
    n = train["alcohol"].value_counts().reindex(vals).to_numpy()
    new = np.r_[True, np.abs(np.diff(fit)) > 1e-12]
    grp = np.cumsum(new)
    steps = pd.DataFrame(dict(alcohol_from=vals, alcohol_to=vals, fitted=fit, wines=n, g=grp)).groupby("g").agg(
        alcohol_from=("alcohol_from", "min"), alcohol_to=("alcohol_to", "max"), fitted_quality=("fitted", "first"),
        wines=("wines", "sum")).reset_index(drop=True)
    steps["predicted_class"] = apply_thresholds(steps.fitted_quality.to_numpy(), thr, labels)
    steps.to_csv(RESULTS / "alcohol_isotonic_steps.csv", index=False, float_format="%.4f")
    print(f"\nfinal isotonic fit: {len(steps)} steps; cut points {np.round(thr, 3)}")
    print(steps.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cls_change = steps.predicted_class.ne(steps.predicted_class.shift())
    print("predicted class by alcohol: " + ", ".join(
        f">= {a:g}: {c}" for a, c in zip(steps.alcohol_from[cls_change], steps.predicted_class[cls_change])))

    test_pred = apply_thresholds(model.predict(test[["alcohol"]]), thr, labels)
    if (SUBMISSIONS / "alcohol_isotonic.csv").exists() and not args.overwrite:
        print("submissions/alcohol_isotonic.csv exists, not overwriting (use --overwrite)")
    else:
        write_submission(test[ID], test_pred, "alcohol_isotonic")
        print(f"wrote submissions/alcohol_isotonic.csv; test class counts "
              f"{pd.Series(test_pred).value_counts().sort_index().to_dict()}")

    # figure: raw means, the isotonic steps and the depth-3 tree
    a = train["alcohol"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    g = pd.DataFrame(dict(b=np.round(a, 1), y=y)).groupby("b").y.agg(["mean", "size"])
    g = g[g["size"] >= 30]
    ax.scatter(g.index, g["mean"], s=np.clip(g["size"] / 15, 6, 80), color=BLUE, alpha=0.45, linewidths=0,
               label="mean quality per 0.1% alcohol (size = wines)")
    xs = pd.DataFrame({"alcohol": np.linspace(a.min(), a.max(), 3000)})
    q = summ.set_index("method").qwk_mean
    ax.step(xs.alcohol, model.predict(xs), where="post", color=RED, linewidth=2,
            label=f"isotonic regression, {len(steps)} steps  (nested-CV QWK {q['isotonic']:.4f})")
    ax.step(xs.alcohol, tree().fit(X, y).predict(xs), where="post", color=BLUE_DARK, linewidth=1.4,
            linestyle="--", label=f"depth-3 tree  ({q['tree depth 3']:.4f})")
    for t_, (lo, hi) in zip(thr, zip(labels[:-1], labels[1:])):
        if 5.0 <= t_ <= 7.0:
            ax.axhline(t_, color=TEXT_2, linewidth=0.7, linestyle=":")
            ax.text(a.max(), t_, f" {lo}|{hi}", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("alcohol (%)")
    ax.set_ylabel("quality")
    ax.set_ylim(4.9, 7.1)
    ax.set_title("Isotonic regression on alcohol only (dotted = QWK cut points of the isotonic fit)", loc="left",
                 fontsize=10.5, color=TEXT)
    ax.grid(color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_isotonic.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
