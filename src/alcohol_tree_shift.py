"""E65: post-hoc shifts on the final alcohol tree (S5): predicted 7 -> 6, predicted 8 -> 7, and both.

Training is untouched. S5's pipeline (depth-3 tree on alcohol, min leaf 100, cut points by fit_thresholds_cd on
5-fold OOF scores, seed 42) gives OOF predictions on train and test predictions from the tree fitted on all of
train. The shifts are applied to those class predictions only. "both": 8 -> 7 and original 7 -> 6 (not chained).

Usage: .venv/Scripts/python src/alcohol_tree_shift.py
Writes results/alcohol_tree_shift_summary.csv and submissions/alcohol_tree_shift_{7to6,8to7,both}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ID, ROOT, TARGET, SUBMISSIONS, apply_thresholds, fit_thresholds_cd, load_data, qwk, write_submission  # noqa: E402,E501


def variants(p):
    both = p.copy()
    both[p == 7], both[p == 8] = 6, 7
    return {"S5 (no shift)": p, "7 -> 6": np.where(p == 7, 6, p), "8 -> 7": np.where(p == 8, 7, p),
            "both": both}


def main():
    train, test = load_data()
    A, y, At = train[["alcohol"]], train[TARGET].to_numpy(), test[["alcohol"]]
    labels = np.sort(np.unique(y))
    mk = lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42)  # noqa: E731
    s, folds = np.zeros(len(y)), list(StratifiedKFold(5, shuffle=True, random_state=42).split(A, y))
    for a, b in folds:
        s[b] = mk().fit(A.iloc[a], y[a]).predict(A.iloc[b])
    thr = fit_thresholds_cd(y, s, labels)
    oof = apply_thresholds(s, thr, labels)
    test_pred = apply_thresholds(mk().fit(A, y).predict(At), thr, labels)
    s5 = pd.read_csv(SUBMISSIONS / "alcohol_tree.csv")
    print("test predictions identical to submissions/alcohol_tree.csv:", bool((s5[TARGET].to_numpy() == test_pred).all()))

    rows = []
    for (name, po), (_, pt) in zip(variants(oof).items(), variants(test_pred).items()):
        q = [qwk(y[b], po[b]) for _, b in folds]
        rows.append(dict(variant=name, oof_qwk=qwk(y, po), fold_mean=np.mean(q), fold_sd=np.std(q),
                         accuracy=(po == y).mean(), train_pred_7=(po == 7).sum(), train_pred_8=(po == 8).sum(),
                         test_pred_7=(pt == 7).sum(), test_pred_8=(pt == 8).sum()))
        if name != "S5 (no shift)":
            write_submission(test[ID], pt, "alcohol_tree_shift_" + name.replace(" -> ", "to").replace(" ", ""))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results" / "alcohol_tree_shift_summary.csv", index=False, float_format="%.6f")
    print(r.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
