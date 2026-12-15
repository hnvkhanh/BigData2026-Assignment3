"""E46: VotingRegressor and VotingClassifier over the alcohol-only glass boxes and the boosted / linear models.

VotingRegressor averages the members' predictions; the average then gets QWK cut points like any other score.
VotingClassifier averages class probabilities (soft) or takes the majority class (hard).

Regressor members (each sees the full DataFrame; the alcohol models select their column themselves):
    tree       depth-3 alcohol tree, min leaf 100 (E34, S5)
    iso        isotonic regression on alcohol, bin 0.2, cap 12.65 (E38)
    lgbm       LightGBM regression, LGBM_BASE, 800 trees (`lgbm_reg`, S3)
    svr        LinearSVR(epsilon 0.5, C 1) on the 11 standardised features (best linear model of E44)
Equal-weight votes of every subset of two or more members are scored.

Classifier members:
    tree_clf   depth-3 alcohol tree classifier, min leaf 100
    lgbm_clf   LightGBM multiclass, LGBM_BASE, 600 trees (as in base_models.py)
    logreg     multinomial logistic regression on the 11 standardised features
Decisions: soft vote -> argmax, soft vote -> expected class + cut points (the repository's usual decision),
hard vote (majority class, ties to the lowest class as in scikit-learn). Every member alone is also scored with
expected class + cut points.

One VotingRegressor (all four members) and one VotingClassifier (all three) are fitted per inner and outer fit.
Sub-ensembles average the fitted members' predictions, which is exactly what an equal-weight Voting* with those
members would return; the script asserts that the full average matches VotingRegressor.predict and
VotingClassifier.predict_proba.

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points fitted on 4-fold inner OOF
scores of each outer training set; paired against the alcohol tree and against lgbm_reg.

Usage:  .venv/Scripts/python src/voting.py      (about 2 minutes)
Writes results/voting_{folds,summary}.csv.
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
REG = ["tree", "iso", "lgbm", "svr"]
CLF = ["tree_clf", "lgbm_clf", "logreg"]


class IsoReg(Iso):
    """alcohol_search.Iso tagged as a regressor. Its bases list BaseEstimator before RegressorMixin, so scikit-learn's
    estimator tags do not mark it as one, and VotingRegressor rejects it."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags


def alcohol_only(est):
    return make_pipeline(ColumnTransformer([("alcohol", "passthrough", ["alcohol"])]), est)


def voting_regressor():
    return VotingRegressor([
        ("tree", alcohol_only(DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42))),
        ("iso", IsoReg(bin=0.2, cap=12.65)),
        ("lgbm", LGBMRegressor(n_estimators=800, **LGBM_BASE)),
        ("svr", make_pipeline(StandardScaler(), LinearSVR(epsilon=0.5, C=1.0, dual="auto", max_iter=200_000,
                                                          random_state=42))),
    ])


def voting_classifier():
    return VotingClassifier([
        ("tree_clf", alcohol_only(DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42))),
        ("lgbm_clf", LGBMClassifier(n_estimators=600, **LGBM_BASE)),
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    ], voting="soft")


def subsets(names):
    return [c for r in range(2, len(names) + 1) for c in combinations(names, r)]


def member_outputs(X_fit, y_fit, X_out, labels):
    """Fit both voting ensembles; return per-member regression scores and class probabilities on X_out."""
    vr = voting_regressor().fit(X_fit, y_fit)
    reg = {n: vr.named_estimators_[n].predict(X_out) for n in REG}
    assert np.allclose(np.mean([reg[n] for n in REG], 0), vr.predict(X_out))
    vc = voting_classifier().fit(X_fit, y_fit)
    assert np.array_equal(vc.classes_, labels)
    prob = {n: vc.named_estimators_[n].predict_proba(X_out) for n in CLF}
    assert np.allclose(np.mean([prob[n] for n in CLF], 0), vc.predict_proba(X_out))
    hard = {n: vc.named_estimators_[n].predict(X_out) for n in CLF}  # integer codes into vc.classes_
    return reg, prob, hard


def scores(reg, prob, labels):
    """Continuous score of every single model and equal-weight vote (regression output or expected class)."""
    out = {n: reg[n] for n in REG}
    out.update({"vote_reg:" + "+".join(c): np.mean([reg[n] for n in c], 0) for c in subsets(REG)})
    out.update({n: prob[n] @ labels for n in CLF})
    out.update({"vote_soft:" + "+".join(c): np.mean([prob[n] for n in c], 0) @ labels for c in subsets(CLF)})
    return out


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
            inner = {}
            for a, b in StratifiedKFold(4, shuffle=True, random_state=seed * 10 + k).split(Xtr, ytr):
                reg, prob, _ = member_outputs(Xtr.iloc[a], ytr[a], Xtr.iloc[b], labels)
                for n, s in scores(reg, prob, labels).items():
                    inner.setdefault(n, np.zeros(len(ytr)))[b] = s
            reg, prob, hard = member_outputs(Xtr, ytr, X.iloc[va], labels)
            yv = y[va]
            for n, s in scores(reg, prob, labels).items():
                pred = apply_thresholds(s, fit_thresholds(ytr, inner[n], labels), labels)
                rows.append(dict(seed=seed, fold=k, model=n, decision="cut points", qwk=qwk(yv, pred),
                                 n_pred_8=int((pred == 8).sum())))
            for c in subsets(CLF):
                p = np.mean([prob[n] for n in c], 0)
                rows.append(dict(seed=seed, fold=k, model="vote_soft:" + "+".join(c), decision="argmax",
                                 qwk=qwk(yv, labels[p.argmax(1)]), n_pred_8=int((labels[p.argmax(1)] == 8).sum())))
                votes = np.column_stack([hard[n] for n in c])
                maj = labels[np.apply_along_axis(lambda v: np.bincount(v, minlength=len(labels)).argmax(), 1, votes)]
                rows.append(dict(seed=seed, fold=k, model="vote_hard:" + "+".join(c), decision="majority",
                                 qwk=qwk(yv, maj), n_pred_8=int((maj == 8).sum())))
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "voting_folds.csv", index=False, float_format="%.6f")
    key = ["seed", "fold"]
    ref_tree = folds[(folds.model == "tree")].set_index(key).qwk
    ref_lgbm = folds[(folds.model == "lgbm")].set_index(key).qwk
    summ = []
    for (m, dec), f in folds.groupby(["model", "decision"], sort=False):
        f = f.set_index(key)
        dt, dl = f.qwk - ref_tree, f.qwk - ref_lgbm
        summ.append(dict(model=m, decision=dec, qwk=f.qwk.mean(), qwk_sd=f.qwk.std(ddof=0),
                         minus_tree=dt.mean(), minus_tree_sd=dt.std(ddof=0), better_tree=int((dt > 0).sum()),
                         worse_tree=int((dt < 0).sum()), minus_lgbm=dl.mean(), minus_lgbm_sd=dl.std(ddof=0),
                         better_lgbm=int((dl > 0).sum()), worse_lgbm=int((dl < 0).sum()),
                         n_pred_8=f.n_pred_8.sum() / len(OUTER_SEEDS)))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "voting_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
