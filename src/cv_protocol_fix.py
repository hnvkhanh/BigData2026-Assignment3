"""E52: fix the CV protocol's cut points, so the folds reproduce S5's class-8 band.

E51 (--vs-s5) found that in most E38 folds the alcohol tree's 12-12.65 % leaf is put in class 7, while S5 (the same
tree fitted on all of train) puts it in 8, and that "band = 8" is worth about +0.004. The cause is the cut-point
fitter: `fit_thresholds` (Nelder-Mead from the class-frequency quantiles) cannot push a cut point past one of a tree's
few leaf values, because QWK is flat between them. `fit_thresholds_cd` (src/common.py) adds exact coordinate descent
over the midpoints between distinct scores.

This reruns the E38 protocol (outer StratifiedKFold(5), seeds 2026-2028, 15 folds; cut points from 4-fold inner OOF
scores) with both fitters, on the same folds and the same inner scores:
    tree        alcohol-only tree, depth 3, min leaf 100 (S5's configuration)
    isotonic    isotonic regression on alcohol, cap 12.65 (E38's best)
    lgbm_reg    LightGBM regression on all 11 features (LGBM_BASE, 800 trees)
For each: inner OOF QWK, outer QWK, and the class given to the 12.0-12.6 % band (alcohol models).

Then the final S5 pipeline with the new fitter (depth 3, leaf 100; cut points from 5-fold OOF on all of train, seed
42): does it reproduce S5's test predictions?

Usage:  .venv/Scripts/python src/cv_protocol_fix.py      (about 5 minutes)
Writes results/cv_protocol_fix_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds,  # noqa: E402
                    fit_thresholds_cd, load_data, qwk)

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
MODELS = {
    "tree": (lambda: DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42), ["alcohol"]),
    "isotonic": (lambda: Iso(cap=12.65), ["alcohol"]),
    "lgbm_reg": (lambda: LGBMRegressor(n_estimators=800, **LGBM_BASE), FEATURES),
}
FITTERS = {"old": fit_thresholds, "cd": fit_thresholds_cd}


def band_class(pred, alc):
    m = (alc >= 11.95) & (alc < 12.65)
    return int(np.bincount(pred[m]).argmax())


def main():
    t0 = time.time()
    train, test = load_data()
    y = train[TARGET].to_numpy()
    alc = train["alcohol"].to_numpy()
    labels = np.sort(np.unique(y))

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y), 1):
            Xtr, ytr = train.iloc[tr].reset_index(drop=True), y[tr]
            for name, (make, cols) in MODELS.items():
                s = np.zeros(len(tr))
                for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(Xtr, ytr):
                    s[b] = make().fit(Xtr.iloc[a][cols], ytr[a]).predict(Xtr.iloc[b][cols])
                sv = make().fit(Xtr[cols], ytr).predict(train.iloc[va][cols])
                for fname, fit in FITTERS.items():
                    thr = fit(ytr, s, labels)
                    p = apply_thresholds(sv, thr, labels)
                    rows.append(dict(seed=seed, fold=k, model=name, fitter=fname,
                                     inner_qwk=qwk(ytr, apply_thresholds(s, thr, labels)), qwk=qwk(y[va], p),
                                     band_class=band_class(p, alc[va]), top_cut=thr[-1],
                                     **{f"cut_{i}": c for i, c in enumerate(thr)}))
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "cv_protocol_fix_folds.csv", index=False, float_format="%.6f")
    w = folds.pivot_table(index=["seed", "fold", "model"], columns="fitter", values=["qwk", "inner_qwk", "band_class"])
    summ = []
    for name in MODELS:
        f = w.xs(name, level="model")
        d = f["qwk"]["cd"] - f["qwk"]["old"]
        summ.append(dict(model=name, qwk_old=f["qwk"]["old"].mean(), qwk_old_sd=f["qwk"]["old"].std(ddof=0),
                         qwk_cd=f["qwk"]["cd"].mean(), qwk_cd_sd=f["qwk"]["cd"].std(ddof=0),
                         cd_minus_old=d.mean(), cd_minus_old_sd=d.std(ddof=0), better=int((d > 0).sum()),
                         worse=int((d < 0).sum()),
                         inner_gain=(f["inner_qwk"]["cd"] - f["inner_qwk"]["old"]).mean(),
                         band8_old=int((f["band_class"]["old"] == 8).sum()),
                         band8_cd=int((f["band_class"]["cd"] == 8).sum()), folds=len(f)))
    summ = pd.DataFrame(summ)

    # final S5 pipeline with the new fitter
    make, cols = MODELS["tree"]
    s = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(train, y):
        s[b] = make().fit(train.iloc[a][cols], y[a]).predict(train.iloc[b][cols])
    st = make().fit(train[cols], y).predict(test[cols])
    s5 = pd.read_csv(SUBMISSIONS / "alcohol_tree.csv").set_index(ID).loc[test[ID], TARGET].to_numpy()
    for fname, fit in FITTERS.items():
        thr = fit(y, s, labels)
        p = apply_thresholds(st, thr, labels)
        print(f"final tree, {fname} fitter: cuts {np.round(thr, 3)}, OOF QWK {qwk(y, apply_thresholds(s, thr, labels)):.4f}, "
              f"{int((p != s5).sum())} test wines differ from S5, band class {band_class(p, test.alcohol.to_numpy())}")

    summ.to_csv(RESULTS / "cv_protocol_fix_summary.csv", index=False, float_format="%.6f")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
