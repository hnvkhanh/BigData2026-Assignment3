"""E70: a gate tree that learns which of two trees (alcohol tree, total-SO2 tree) to believe for each wine.

Base trees: depth-3, min-leaf-100 regression trees on one feature (alcohol; total SO2), as in E34 / E37. Their OOF scores
come from the base folds (common.folds). In each outer training set, each base tree's QWK cut points are fitted on its
training OOF scores and turned into predicted LABELS (3..8). The gate sees labels, not regression values.

Gate: DecisionTreeClassifier, target = 1 when the SO2 tree's label is closer to the truth than the alcohol tree's
(ties -> 0). Output = the chosen tree's label. Variants (inputs; weighting):
    full       alcohol, total SO2, alcohol-tree label, SO2-tree label
    labels     the two labels only
    raw        alcohol, total SO2 only (no labels)
  weighted: sample weight = |err_alc^2 - err_so2^2| (the squared-error stake of the choice); unweighted: weight 1.
Gate depth (1-4) and min leaf (50-400) are chosen by 4-fold inner CV QWK on the outer training rows.
Compared on the same outer folds (3 repeats of 5-fold StratifiedKFold over the OOF rows): alcohol tree alone, SO2 tree alone,
oracle (pick the better label per wine; upper bound, not a model), gate.

Usage: .venv/Scripts/python src/gate_tree.py
Writes results/gate_tree_folds.csv, results/gate_tree_summary.csv, results/gate_tree_leaves.csv (prints only otherwise).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, TARGET, apply_thresholds, fit_thresholds_cd, folds, load_data, qwk)  # noqa: E402

RESULTS = ROOT / "results"
BASE = dict(max_depth=3, min_samples_leaf=100, random_state=42)
GRID = list(ParameterGrid({"max_depth": [1, 2, 3, 4], "min_samples_leaf": [50, 100, 200, 400]}))
ALC, SO2 = "alcohol", "total sulfur dioxide"
VARIANTS = [("full", True), ("full", False), ("labels", True), ("labels", False), ("raw", True), ("raw", False)]


def oof_scores(train, y, feature):
    o = np.zeros(len(y))
    for a, b in folds(y):
        o[b] = DecisionTreeRegressor(**BASE).fit(train[[feature]].iloc[a], y[a]).predict(train[[feature]].iloc[b])
    return o


def design(kind, alc, so2, la, ls):
    cols = {"full": [alc, so2, la, ls], "labels": [la, ls], "raw": [alc, so2]}[kind]
    return np.column_stack(cols)


def fit_gate(X, y, la, ls, weighted, params):
    ea, es = (y - la) ** 2.0, (y - ls) ** 2.0
    target = (es < ea).astype(int)
    w = np.abs(ea - es) if weighted else np.ones(len(y))
    if w.sum() == 0:
        w = np.ones(len(y))
    return DecisionTreeClassifier(random_state=0, **params).fit(X, target, sample_weight=w)


def choose(gate, X, la, ls):
    return np.where(gate.predict(X) == 1, ls, la)


def main():
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    sa, ss = oof_scores(train, y, ALC), oof_scores(train, y, SO2)
    alc, so2 = train[ALC].to_numpy(), train[SO2].to_numpy()
    rows, leaves = [], []
    for rep in range(3):
        outer = list(StratifiedKFold(5, shuffle=True, random_state=2026 + rep).split(np.zeros(len(y)), y))
        for k, (tr, va) in enumerate(outer):
            la_tr = apply_thresholds(sa[tr], fit_thresholds_cd(y[tr], sa[tr], labels), labels)
            ls_tr = apply_thresholds(ss[tr], fit_thresholds_cd(y[tr], ss[tr], labels), labels)
            ta, ts = fit_thresholds_cd(y[tr], sa[tr], labels), fit_thresholds_cd(y[tr], ss[tr], labels)
            la_va, ls_va = apply_thresholds(sa[va], ta, labels), apply_thresholds(ss[va], ts, labels)
            base = dict(rep=rep, fold=k, alcohol_tree=qwk(y[va], la_va), so2_tree=qwk(y[va], ls_va),
                        oracle=qwk(y[va], np.where(np.abs(y[va] - ls_va) < np.abs(y[va] - la_va), ls_va, la_va)))
            inner = list(StratifiedKFold(4, shuffle=True, random_state=7).split(np.zeros(len(tr)), y[tr]))
            for kind, weighted in VARIANTS:
                X_tr, X_va = design(kind, alc[tr], so2[tr], la_tr, ls_tr), design(kind, alc[va], so2[va], la_va, ls_va)
                best, best_p = -9, None
                for p in GRID:
                    sc = []
                    for a, b in inner:
                        g = fit_gate(X_tr[a], y[tr][a], la_tr[a], ls_tr[a], weighted, p)
                        sc.append(qwk(y[tr][b], choose(g, X_tr[b], la_tr[b], ls_tr[b])))
                    if np.mean(sc) > best:
                        best, best_p = np.mean(sc), p
                g = fit_gate(X_tr, y[tr], la_tr, ls_tr, weighted, best_p)
                pick = g.predict(X_va)
                pred = np.where(pick == 1, ls_va, la_va)
                name = f"gate_{kind}_{'w' if weighted else 'u'}"
                base[name] = qwk(y[va], pred)
                base[name + "_so2_share"] = pick.mean()
                base[name + "_depth"] = best_p["max_depth"]
            rows.append(base)
            print(f"rep {rep} fold {k}: alc {base['alcohol_tree']:.4f} so2 {base['so2_tree']:.4f} "
                  f"oracle {base['oracle']:.4f} full_w {base['gate_full_w']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "gate_tree_folds.csv", index=False)
    summ = []
    for c in [c for c in df.columns if c not in ("rep", "fold") and not c.endswith(("_share", "_depth"))]:
        d = df[c] - df["alcohol_tree"]
        s = dict(model=c, qwk=df[c].mean(), qwk_sd=df[c].std(), minus_alcohol_tree=d.mean(), minus_sd=d.std(),
                 folds_better=int((d > 0).sum()), folds_worse=int((d < 0).sum()),
                 so2_share=df.get(c + "_so2_share", pd.Series([np.nan])).mean(),
                 mean_depth=df.get(c + "_depth", pd.Series([np.nan])).mean())
        summ.append(s)
    S = pd.DataFrame(summ)
    S.to_csv(RESULTS / "gate_tree_summary.csv", index=False)
    print(S.round(4).to_string(index=False))

    # readable gate on all rows (full inputs, weighted, depth 3 / min leaf 100) to show what it learned
    ta, ts = fit_thresholds_cd(y, sa, labels), fit_thresholds_cd(y, ss, labels)
    la, ls = apply_thresholds(sa, ta, labels), apply_thresholds(ss, ts, labels)
    X = design("full", alc, so2, la, ls)
    g = fit_gate(X, y, la, ls, True, dict(max_depth=3, min_samples_leaf=100))
    names = ["alcohol", "total_SO2", "alcohol_tree_label", "so2_tree_label"]
    print(export_text(g, feature_names=names, show_weights=True))
    leaf = g.apply(X)
    out = []
    for l in np.unique(leaf):
        m = leaf == l
        out.append(dict(leaf=l, n=int(m.sum()), use_so2=int(g.predict(X[m][:1])[0]),
                        acc_alc=(la[m] == y[m]).mean(), acc_so2=(ls[m] == y[m]).mean(),
                        mse_alc=((la[m] - y[m]) ** 2).mean(), mse_so2=((ls[m] - y[m]) ** 2).mean()))
    L = pd.DataFrame(out)
    L.to_csv(RESULTS / "gate_tree_leaves.csv", index=False)
    print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
