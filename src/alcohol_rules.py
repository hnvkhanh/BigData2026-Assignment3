"""E65: a manual rule list on alcohol, searched directly for QWK.

A rule list is k alcohol intervals, each with a class: "if alcohol < c1 predict a1, elif alcohol < c2 predict a2, ...".
Cut points and classes (free: not forced to be monotone) are searched to maximise training QWK, with at least
MIN_LEAF wines per interval: random restarts, then exhaustive coordinate descent (move one cut anywhere / change one
class) until nothing improves. k = 3..7 intervals are compared with S5's pipeline (depth-3 tree + fit_thresholds_cd)
on the same 25 folds (5 repeats x 5-fold, seeds 2040-2044), each fitted on the training part only.

Usage: .venv/Scripts/python src/alcohol_rules.py
Writes results/alcohol_rules_{folds,summary}.csv, results/alcohol_rules_final.csv, submissions/alcohol_rules_k<k>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ID, ROOT, TARGET, apply_thresholds, fit_thresholds_cd, load_data, qwk, write_submission  # noqa: E402

LABELS = np.arange(3, 9)
W = (LABELS[:, None] - LABELS[None, :]) ** 2.0
MIN_LEAF, RESTARTS, KS = 100, 6, [3, 4, 5, 6, 7]


def table(a, y):
    u = np.unique(a)
    C = np.zeros((len(u), 6))
    np.add.at(C, (np.searchsorted(u, a), y - 3), 1)
    return u, np.vstack([np.zeros(6), np.cumsum(C, 0)])  # prefix sums, row i = wines with value index < i


def score(P, bounds, classes):
    """QWK of the rule list; bounds = sorted prefix positions incl. 0 and m; None if a leaf is too small."""
    cm = np.zeros((6, 6))
    for lo, hi, c in zip(bounds[:-1], bounds[1:], classes):
        seg = P[hi] - P[lo]
        if seg.sum() < MIN_LEAF:
            return -1.0
        cm[:, c - 3] += seg
    n = cm.sum()
    e = np.outer(cm.sum(1), cm.sum(0)) / n
    d = (W * e).sum()
    return 1 - (W * cm).sum() / d if d > 0 else -1.0


def search(a, y, k, rng):
    u, P = table(a, y)
    m = len(u)
    best = (-2, None, None)
    for r in range(RESTARTS):
        cuts = sorted(rng.choice(np.arange(1, m), k - 1, replace=False)) if r else \
            [int(m * q) for q in np.linspace(0, 1, k + 1)[1:-1]]
        cls = sorted(rng.choice(LABELS[1:5], k)) if r else [5, 6, 7, 8, 7, 6, 5][:k]
        b, c = [0, *cuts, m], list(cls)
        cur = score(P, b, c)
        improved = True
        while improved:
            improved = False
            for i in range(1, k):                      # move each cut anywhere between its neighbours
                for pos in range(b[i - 1] + 1, b[i + 1]):
                    if pos != b[i]:
                        nb = b[:i] + [pos] + b[i + 1:]
                        s = score(P, nb, c)
                        if s > cur + 1e-9:
                            b, cur, improved = nb, s, True
            for i in range(k):                         # change each class
                for lab in LABELS:
                    if lab != c[i]:
                        nc = c[:i] + [int(lab)] + c[i + 1:]
                        s = score(P, b, nc)
                        if s > cur + 1e-9:
                            c, cur, improved = nc, s, True
        if cur > best[0]:
            best = (cur, b, c)
    cur, b, c = best
    # cut value = midpoint between the last value of a leaf and the first of the next
    cuts = [(u[i - 1] + u[i]) / 2 for i in b[1:-1]]
    return cur, cuts, c


def predict(cuts, classes, a):
    return np.asarray(classes)[np.searchsorted(cuts, a, side="right")]


def s5_fit(a, y):
    A = pd.DataFrame({"alcohol": a})
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(A, y):
        s[va] = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42).fit(A.iloc[tr], y[tr]) \
            .predict(A.iloc[va])
    thr = fit_thresholds_cd(y, s, LABELS)
    m = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42).fit(A, y)
    return lambda x: apply_thresholds(m.predict(pd.DataFrame({"alcohol": x})), thr, LABELS)


def rule_text(cuts, classes):
    lines = []
    for i, c in enumerate(classes):
        lo = "-inf" if i == 0 else f"{cuts[i - 1]:.3f}"
        hi = "inf" if i == len(classes) - 1 else f"{cuts[i]:.3f}"
        lines.append(f"{lo} <= alcohol < {hi}  ->  {c}")
    return lines


def main():
    train, test = load_data()
    a, y = train["alcohol"].to_numpy(), train[TARGET].to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for rep in range(5):
        for f, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2040 + rep).split(a, y), 1):
            row = dict(rep=rep, fold=f, s5=qwk(y[va], s5_fit(a[tr], y[tr])(a[va])))
            for k in KS:
                _, cuts, cls = search(a[tr], y[tr], k, rng)
                row[f"rules_k{k}"] = qwk(y[va], predict(cuts, cls, a[va]))
            rows.append(row)
            print(", ".join(f"{k} {v:.4f}" for k, v in row.items() if k not in ("rep", "fold")), flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(ROOT / "results" / "alcohol_rules_folds.csv", index=False, float_format="%.6f")
    out = []
    for col in [c for c in cv.columns if c not in ("rep", "fold")]:
        d = cv[col] - cv["s5"]
        out.append(dict(model=col, qwk_mean=cv[col].mean(), qwk_sd=cv[col].std(ddof=0), minus_s5=d.mean(),
                        minus_s5_sd=d.std(ddof=0), folds_better=int((d > 0).sum()), folds_worse=int((d < 0).sum())))
    s = pd.DataFrame(out)
    s.to_csv(ROOT / "results" / "alcohol_rules_summary.csv", index=False, float_format="%.6f")
    print("\n" + s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    final = []
    for k in KS:
        q, cuts, cls = search(a, y, k, np.random.default_rng(1))
        print(f"\nk={k}: train QWK {q:.4f}")
        for line in rule_text(cuts, cls):
            print("  " + line)
        final.append(dict(k=k, train_qwk=q, cuts=" ".join(f"{c:.3f}" for c in cuts), classes=" ".join(map(str, cls))))
        write_submission(test[ID], predict(cuts, cls, test["alcohol"].to_numpy()), f"alcohol_rules_k{k}")
    pd.DataFrame(final).to_csv(ROOT / "results" / "alcohol_rules_final.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
