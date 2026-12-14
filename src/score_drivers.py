"""Why does the best model score what it scores, and which features does the score depend on?

LightGBM regression with the `lgbm_reg` settings (base_models.LGBM_BASE, 800 trees) is refitted on feature subsets
with the base 5-fold CV, and every variant is scored with the nested CV of ensemble.py (cut points fitted on 4/5 of
the OOF rows, scored on the other 1/5, outer seed 2026), so the numbers are comparable with
results/ensemble_cv_all.csv. Paired differences use the same outer folds, which removes most of the fold noise.

Analyses:
    single       each feature on its own
    drop         all features but one (drop-column importance: QWK lost when the model never sees the feature)
    permutation  the full model with one feature shuffled in the validation rows (QWK lost when the feature's
                 information is destroyed at prediction time), 5 repeats
    forward      greedy forward selection: add the feature that raises nested QWK most, until all 11 are in
    variants     alcohol encodings: raw, whole-number band, band + the other 10 features, ...
    ceiling      if lgbm_clf's predicted class probabilities were exactly right, what QWK would its own
                 predictions get? (labels resampled from those probabilities, 200 draws)

    seeds        the full model with 5 LightGBM seeds: how much the score moves by chance alone

Writes results/score_drivers.csv, score_forward.csv, score_variants.csv, score_ceiling.json.
Usage:  python src/score_drivers.py        (about 2 minutes on 28 cores)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE, OOF_DIR  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
N_PERM = 5
N_CEILING = 200


def oof_score(X, y, base_folds, keep_models=False):
    """Base 5-fold CV of the lgbm_reg model on the columns of X."""
    score, models = np.zeros(len(y)), []
    for tr, va in base_folds:
        m = LGBMRegressor(n_estimators=800, **LGBM_BASE).fit(X.iloc[tr], y[tr])
        score[va] = m.predict(X.iloc[va])
        models.append(m)
    return (score, models) if keep_models else score


def nested(score, y, labels, outer, thresholds=None, eval_score=None):
    """Per-outer-fold QWK: cut points fitted on the fitting rows of `score`, applied to the held-out rows of
    `eval_score` (default: `score`). Pass cached `thresholds` to skip refitting them."""
    eval_score = score if eval_score is None else eval_score
    out = []
    for i, (tr, va) in enumerate(outer):
        thr = thresholds[i] if thresholds is not None else fit_thresholds(y[tr], score[tr], labels)
        out.append(qwk(y[va], apply_thresholds(eval_score[va], thr, labels)))
    return np.array(out)


def main():
    t0 = time.time()
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    X = train[FEATURES].copy()
    base_folds = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    order = FEATURES + ["alcohol band"]

    def cv(cols, frame=X):
        # fixed column order: colsample_bytree makes LightGBM depend on it (worth up to ~0.002 QWK on its own)
        return nested(oof_score(frame[sorted(cols, key=order.index)], y, base_folds), y, labels, outer)

    # ---- full model (must reproduce single:lgbm_reg in results/ensemble_cv_all.csv)
    full_score, full_models = oof_score(X, y, base_folds, keep_models=True)
    full_thr = [fit_thresholds(y[tr], full_score[tr], labels) for tr, _ in outer]
    full = nested(full_score, y, labels, outer, thresholds=full_thr)
    print(f"full model: nested QWK {full.mean():.4f} +/- {full.std():.4f}  ({time.time() - t0:.0f}s)")

    # ---- how much the score moves with nothing but the LightGBM seed
    seed_qwk = []
    for seed in range(5):
        s = np.zeros(len(y))
        for tr, va in base_folds:
            m = LGBMRegressor(n_estimators=800, **(LGBM_BASE | {"random_state": seed})).fit(X.iloc[tr], y[tr])
            s[va] = m.predict(X.iloc[va])
        seed_qwk.append(float(nested(s, y, labels, outer).mean()))
    print(f"seed noise: {np.mean(seed_qwk):.4f} +/- {np.std(seed_qwk):.4f} over 5 seeds")

    # ---- per-feature: alone, dropped, permuted
    rng = np.random.default_rng(0)
    rows = []
    for f in FEATURES:
        alone = cv([f])
        without = cv([c for c in FEATURES if c != f])
        perm = []
        for _ in range(N_PERM):
            s = np.zeros(len(y))
            for (tr, va), m in zip(base_folds, full_models):
                Xv = X.iloc[va].copy()
                Xv[f] = rng.permutation(Xv[f].to_numpy())
                s[va] = m.predict(Xv)
            perm.append(full - nested(full_score, y, labels, outer, thresholds=full_thr, eval_score=s))
        perm = np.array(perm)  # (repeats, outer folds)
        d = full - without
        rows.append({"feature": f, "qwk_alone": alone.mean(), "qwk_alone_sd": alone.std(),
                     "qwk_without": without.mean(), "drop_loss": d.mean(), "drop_loss_sd": d.std(),
                     "drop_folds_hurt": int((d > 0).sum()),
                     "perm_loss": perm.mean(), "perm_loss_sd": perm.mean(0).std()})
        print(f"  {f:22s} alone {alone.mean():.4f}  drop-loss {d.mean():+.4f}  perm-loss {perm.mean():+.4f}")
    drivers = pd.DataFrame(rows)
    shap = pd.read_csv(RESULTS / "shap_importance_lgbm.csv", index_col=0)
    drivers["shap_share_pct"] = drivers["feature"].map(shap["share_pct"])
    drivers["full_qwk"] = full.mean()
    drivers.sort_values("perm_loss", ascending=False).to_csv(RESULTS / "score_drivers.csv", index=False)
    print(f"per-feature done ({time.time() - t0:.0f}s)")

    # ---- greedy forward selection
    chosen, remaining, fwd = [], list(FEATURES), []
    while remaining:
        trials = {f: cv(chosen + [f]) for f in remaining}
        best = max(trials, key=lambda f: trials[f].mean())
        chosen.append(best)
        remaining.remove(best)
        s = trials[best]
        prev = fwd[-1]["folds"] if fwd else np.zeros(len(outer))
        fwd.append({"step": len(chosen), "added": best, "qwk": s.mean(), "qwk_sd": s.std(),
                    "gain": (s - prev).mean(), "gain_sd": (s - prev).std(), "gap_to_full": (full - s).mean(),
                    "folds": s})
        print(f"  + {best:22s} {s.mean():.4f}")
    pd.DataFrame(fwd).drop(columns="folds").to_csv(RESULTS / "score_forward.csv", index=False)
    print(f"forward selection done ({time.time() - t0:.0f}s)")

    # ---- alcohol encodings
    Xb = X.copy()
    Xb["alcohol band"] = np.floor(Xb["alcohol"] + 1e-9)
    rest = [c for c in FEATURES if c != "alcohol"]
    variants = [
        ("alcohol only (raw value)", ["alcohol"]),
        ("alcohol band only (whole-number part)", ["alcohol band"]),
        ("alcohol band + the other 10 features", ["alcohol band"] + rest),
        ("all 11 features (lgbm_reg)", FEATURES),
        ("all 11 features + alcohol band", FEATURES + ["alcohol band"]),
        ("the 10 features without alcohol", rest),
    ]
    vrows = []
    for name, cols in variants:
        s = cv(cols, Xb)
        vrows.append({"variant": name, "qwk": s.mean(), "qwk_sd": s.std(), "vs_full": (s - full).mean(),
                      "vs_full_sd": (s - full).std(), "n_features": len(cols)})
        print(f"  {name:40s} {s.mean():.4f}")
    pd.DataFrame(vrows).to_csv(RESULTS / "score_variants.csv", index=False)

    # ---- ceiling: resample labels from lgbm_clf's own probabilities
    d = np.load(OOF_DIR / "lgbm_clf.npz")
    P, sc = d["oof_proba"], d["oof_score"]
    pred = np.zeros(len(y), dtype=int)
    for tr, va in outer:
        pred[va] = apply_thresholds(sc[va], fit_thresholds(y[tr], sc[tr], labels), labels)
    cum = P.cumsum(1)
    sims = []
    for _ in range(N_CEILING):
        u = rng.random(len(y))[:, None]
        y_sim = labels[(u > cum).sum(1).clip(0, len(labels) - 1)]
        sims.append(qwk(y_sim, pred))
    ceiling = {"model": "lgbm_clf", "actual_qwk": float(qwk(y, pred)), "simulated_qwk_mean": float(np.mean(sims)),
               "simulated_qwk_sd": float(np.std(sims)), "draws": N_CEILING,
               "mean_max_proba": float(P.max(1).mean()), "full_lgbm_reg_qwk": float(full.mean()),
               "full_lgbm_reg_qwk_sd": float(full.std()), "seed_qwk": seed_qwk}
    (RESULTS / "score_ceiling.json").write_text(json.dumps(ceiling, indent=2))
    print(f"ceiling: actual {ceiling['actual_qwk']:.4f}, if the probabilities were right "
          f"{ceiling['simulated_qwk_mean']:.4f} +/- {ceiling['simulated_qwk_sd']:.4f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
