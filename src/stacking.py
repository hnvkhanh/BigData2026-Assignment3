"""E47: StackingRegressor of isotonic regression on alcohol and lgbm_reg.

E46's best vote was the equal-weight average of isotonic + lgbm_reg (0.4209 vs 0.4193 for lgbm_reg, within noise).
StackingRegressor learns the weights instead: it fits each member on 5 internal folds, and a final estimator on
those out-of-fold predictions; the members are then refitted on all rows.

    iso        isotonic regression on alcohol, bin 0.2, cap 12.65 (E38)
    lgbm       LightGBM regression, LGBM_BASE, 800 trees (`lgbm_reg`, S3)

Final estimators:
    ridge      RidgeCV (StackingRegressor's default)
    nnls       LinearRegression(positive=True): non-negative weights plus an intercept

References from the same fitted members (stack.estimators_ are the members refitted on all rows): each member alone
and the E46 equal-weight vote. QWK only sees the order of the score, so the intercept does not matter, and a stack
differs from the 50/50 vote only through the ratio of the two weights.

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; QWK cut points fitted on 4-fold inner OOF
scores of each outer training set; paired against lgbm_reg and against the vote. The stack's internal folds are
KFold(5, shuffle=True, random_state=42).

Usage:  .venv/Scripts/python src/stacking.py      (about 2.5 minutes)
Writes results/stacking_{folds,summary,weights}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402
from voting import IsoReg  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
FINALS = {"ridge": lambda: RidgeCV(), "nnls": lambda: LinearRegression(positive=True)}


def stack(final):
    return StackingRegressor([("iso", IsoReg(bin=0.2, cap=12.65)),
                              ("lgbm", LGBMRegressor(n_estimators=800, **LGBM_BASE))],
                             final_estimator=FINALS[final](), cv=KFold(5, shuffle=True, random_state=42))


def outputs(X_fit, y_fit, X_out):
    """Scores of both stacks, their members and the 50/50 vote on X_out; final-estimator weights."""
    out, weights = {}, {}
    for final in FINALS:
        st = stack(final).fit(X_fit, y_fit)
        out[f"stack_{final}"] = st.predict(X_out)
        fe = st.final_estimator_
        weights[final] = dict(w_iso=fe.coef_[0], w_lgbm=fe.coef_[1], intercept=fe.intercept_)
    members = {n: m.predict(X_out) for n, m in st.named_estimators_.items()}
    out.update(members)
    out["vote_50_50"] = (members["iso"] + members["lgbm"]) / 2
    return out, weights


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    rows, wrows = [], []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1):
            Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
            inner = {}
            for a, b in StratifiedKFold(4, shuffle=True, random_state=seed * 10 + k).split(Xtr, ytr):
                for n, s in outputs(Xtr.iloc[a], ytr[a], Xtr.iloc[b])[0].items():
                    inner.setdefault(n, np.zeros(len(ytr)))[b] = s
            out, weights = outputs(Xtr, ytr, X.iloc[va])
            for n, s in out.items():
                pred = apply_thresholds(s, fit_thresholds(ytr, inner[n], labels), labels)
                rows.append(dict(seed=seed, fold=k, model=n, qwk=qwk(y[va], pred), n_pred_8=int((pred == 8).sum())))
            for final, w in weights.items():
                wrows.append(dict(seed=seed, fold=k, final=final, **w))
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "stacking_folds.csv", index=False, float_format="%.6f")
    w = pd.DataFrame(wrows)
    w["share_iso"] = w.w_iso / (w.w_iso + w.w_lgbm)
    _, full_w = outputs(X, y, X.iloc[:1])
    for final, fw in full_w.items():
        w = pd.concat([w, pd.DataFrame([dict(seed="all", fold="all", final=final, **fw,
                                             share_iso=fw["w_iso"] / (fw["w_iso"] + fw["w_lgbm"]))])])
    w.to_csv(RESULTS / "stacking_weights.csv", index=False, float_format="%.6f")

    key = ["seed", "fold"]
    ref = {r: folds[folds.model == r].set_index(key).qwk for r in ("lgbm", "vote_50_50")}
    summ = []
    for m, f in folds.groupby("model", sort=False):
        f = f.set_index(key)
        r = dict(model=m, qwk=f.qwk.mean(), qwk_sd=f.qwk.std(ddof=0), n_pred_8=f.n_pred_8.sum() / len(OUTER_SEEDS))
        for rn, rq in ref.items():
            d = f.qwk - rq
            r.update({f"minus_{rn}": d.mean(), f"minus_{rn}_sd": d.std(ddof=0), f"better_{rn}": int((d > 0).sum()),
                      f"worse_{rn}": int((d < 0).sum())})
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "stacking_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(w.groupby("final")[["w_iso", "w_lgbm", "intercept", "share_iso"]].agg(["mean", "std"]).round(3))
        print(w[w.seed == "all"].to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
