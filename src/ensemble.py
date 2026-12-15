"""Combine the base models saved in oof/ (run src/base_models.py first).

Every combiner learns its weights and its QWK rounding thresholds from out-of-fold (OOF) predictions. To score a
combiner fairly, it is fitted on 4/5 of the OOF rows and scored on the other 1/5 (outer 5-fold, different seed
from the base-model folds), so the tuned thresholds are never scored on the rows they were fitted on.

Combiners:
    single:<m>   one base model, thresholds only
    avg          unweighted mean of standardised scores
    nnls         non-negative least squares of quality on standardised scores (linear stacking)
    tutz         joint ensemble of Tutz (2021) as used by Buczak et al. (2025): weighted mean of class
                 probabilities, weight proportional to each model's QWK on the fitting rows; then expected
                 class + thresholds.  tutz_argmax is the paper's plain most-probable-class prediction.
    hill         greedy forward selection with replacement (Caruana et al., 2004) on standardised scores
    stack_lr     multinomial logistic regression on all class probabilities and scores, then expected class

--fitter cd fits the cut points with fit_thresholds_cd (exact coordinate descent, E52) instead of fit_thresholds.

Usage:  python src/ensemble.py [--models clm rfsp ...] [--write tutz nnls ...] [--tag name] [--overwrite] [--fitter cd]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, load_data, qwk, qwk_fast, write_submission  # noqa: E402

fit_thresholds = common.fit_thresholds  # replaced by common.fit_thresholds_cd with --fitter cd

OOF_DIR = ROOT / "oof"
RESULTS = ROOT / "results"


def load_oof(names=None):
    files = sorted(OOF_DIR.glob("*.npz"))
    out = {f.stem: dict(np.load(f)) for f in files if names is None or f.stem in names}
    if not out:
        sys.exit("no OOF files found; run src/base_models.py first")
    return out


# ---------------------------------------------------------------- combiners
# Each combiner: fit(models, rows, y_rows, labels) -> predict(split, rows) returning a continuous score, where
# split is "oof" or "test" and rows indexes into that split (None = all rows).

def _take(models, m, key, split, rows):
    a = models[m][f"{split}_{key}"]
    return a if rows is None else a[rows]


def zscores(models, names, split, rows, stats):
    return np.column_stack([(_take(models, m, "score", split, rows) - stats[m][0]) / stats[m][1] for m in names])


def fit_stats(models, names, rows):
    return {m: (models[m]["oof_score"][rows].mean(), models[m]["oof_score"][rows].std()) for m in names}


def comb_single(m):
    def fit(models, rows, y, labels):
        return lambda split, r: _take(models, m, "score", split, r)
    return fit


def comb_avg(models, rows, y, labels):
    names = list(models)
    st = fit_stats(models, names, rows)
    return lambda split, r: zscores(models, names, split, r, st).mean(1)


def comb_nnls(models, rows, y, labels):
    names = list(models)
    st = fit_stats(models, names, rows)
    w, _ = nnls(zscores(models, names, "oof", rows, st), y - y.mean())
    fit.weights = dict(zip(names, w))
    return lambda split, r: zscores(models, names, split, r, st) @ w


def _proba_models(models):
    return [m for m in models if "oof_proba" in models[m]]


def _model_qwk(score, y, labels):
    return qwk(y, apply_thresholds(score, fit_thresholds(y, score, labels), labels))


def comb_tutz(models, rows, y, labels):
    names = _proba_models(models)
    perf = np.array([_model_qwk(models[m]["oof_score"][rows], y, labels) for m in names])
    w = np.clip(perf, 0, None) / np.clip(perf, 0, None).sum()
    fit.weights = dict(zip(names, w))
    vals = labels.astype(float)
    return lambda split, r: sum(wi * _take(models, m, "proba", split, r) for wi, m in zip(w, names)) @ vals


def comb_hill(models, rows, y, labels, n_iter=25):
    names = list(models)
    st = fit_stats(models, names, rows)
    Z = zscores(models, names, "oof", rows, st)
    k = len(labels)
    y_codes = np.searchsorted(labels, y)
    cum = np.cumsum(np.bincount(y_codes, minlength=k))[:-1] / len(y)

    def proxy(s):  # QWK with frequency-matched thresholds: cheap stand-in for fully tuned thresholds
        return qwk_fast(y_codes, np.searchsorted(np.quantile(s, cum), s), k)

    counts = np.zeros(len(names))
    for _ in range(n_iter):
        trial = [proxy(Z @ (counts + np.eye(len(names))[j])) for j in range(len(names))]
        counts[int(np.argmax(trial))] += 1
    w = counts / counts.sum()
    fit.weights = dict(zip(names, w))
    return lambda split, r: zscores(models, names, split, r, st) @ w


def comb_stack_lr(models, rows, y, labels):
    pnames, names = _proba_models(models), list(models)
    st = fit_stats(models, names, rows)

    def feats(split, r):
        P = [np.log(np.clip(_take(models, m, "proba", split, r), 1e-6, 1)) for m in pnames]
        return np.hstack(P + [zscores(models, names, split, r, st)])

    lr = LogisticRegression(C=0.05, max_iter=3000).fit(feats("oof", rows), y)
    vals = lr.classes_.astype(float)
    return lambda split, r: lr.predict_proba(feats(split, r)) @ vals


def fit(models, rows, y, labels, combiner):
    fit.weights = None
    predict = combiner(models, rows, y, labels)
    thr = fit_thresholds(y, predict("oof", rows), labels)
    return predict, thr, fit.weights


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="subset of oof/ models (default: all)")
    ap.add_argument("--write", nargs="*", default=None,
                    help="combiners to write submissions for (default: the best two by nested CV)")
    ap.add_argument("--tag", default="", help="suffix for the results CSV and submission names, e.g. 'with_cat'")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing submission file (they may already be on Kaggle)")
    ap.add_argument("--fitter", choices=["old", "cd"], default="old",
                    help="cut-point fitter: fit_thresholds (old) or fit_thresholds_cd (E52)")
    args = ap.parse_args()
    if args.fitter == "cd":
        global fit_thresholds
        fit_thresholds = common.fit_thresholds_cd
    suffix = f"_{args.tag}" if args.tag else ""

    train, test = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    models = load_oof(args.models)
    print("models:", ", ".join(models))

    combiners = {f"single:{m}": comb_single(m) for m in models}
    combiners |= dict(avg=comb_avg, nnls=comb_nnls, tutz=comb_tutz, hill=comb_hill, stack_lr=comb_stack_lr)
    if not _proba_models(models):
        combiners.pop("tutz"), combiners.pop("stack_lr")

    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    rows = []
    for name, comb in combiners.items():
        fold_scores = []
        for tr, va in outer:
            predict, thr, _ = fit(models, tr, y[tr], labels, comb)
            fold_scores.append(qwk(y[va], apply_thresholds(predict("oof", va), thr, labels)))
        rows.append(dict(method=name, qwk_mean=np.mean(fold_scores), qwk_std=np.std(fold_scores)))
        print(f"{name:20s} nested-CV QWK {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}")

    if "tutz" in combiners:  # the paper's prediction rule: most probable class, no thresholds
        pn = _proba_models(models)
        sc = []
        for tr, va in outer:
            perf = np.array([_model_qwk(models[m]["oof_score"][tr], y[tr], labels) for m in pn])
            w = np.clip(perf, 0, None) / np.clip(perf, 0, None).sum()
            P = sum(wi * models[m]["oof_proba"][va] for wi, m in zip(w, pn))
            sc.append(qwk(y[va], labels[P.argmax(1)]))
        rows.append(dict(method="tutz_argmax", qwk_mean=np.mean(sc), qwk_std=np.std(sc)))
        print(f"{'tutz_argmax':20s} nested-CV QWK {np.mean(sc):.4f} +/- {np.std(sc):.4f}")

    res = pd.DataFrame(rows).sort_values("qwk_mean", ascending=False).reset_index(drop=True)
    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / f"ensemble_cv{suffix}.csv", index=False)
    print("\n" + res.to_string(index=False, float_format="%.4f"))

    to_write = args.write if args.write is not None else [m for m in res.method if m in combiners][:2]
    all_rows = np.arange(len(y))
    for name in to_write:
        out_name = "ens_" + name.replace(":", "_") + suffix
        if (SUBMISSIONS / f"{out_name}.csv").exists() and not args.overwrite:
            print(f"\n{name}: submissions/{out_name}.csv exists, not overwriting (use --tag or --overwrite)")
            continue
        predict, thr, weights = fit(models, all_rows, y, labels, combiners[name])
        pred = apply_thresholds(predict("test", None), thr, labels)
        path = write_submission(test[ID], pred, out_name)
        dist = pd.Series(pred).value_counts().sort_index().to_dict()
        print(f"\n{name}: wrote {path.name}  test class counts {dist}")
        if weights:
            print("  weights:", {m: round(float(w), 3) for m, w in weights.items() if w > 0})


if __name__ == "__main__":
    main()
