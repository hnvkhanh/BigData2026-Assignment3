"""E67: majority (mode) vote over the base models' class predictions.

Idea from the 3rd-place solution of Kaggle Playground S3E5 (wine quality, QWK): take each model's final class
prediction and, row by row, keep the most frequent class. There every input was a finished submission; here each
base model is first turned into classes with its own QWK thresholds, fitted on the fitting rows only.

Protocol: the outer 5-fold of ensemble.py (seed 2026). In each outer fold, for every model: fit thresholds on the
4/5 fitting rows of its OOF score, predict classes on the held-out 1/5. The vote then combines those classes, so no
held-out label is used anywhere. Model subsets that depend on scores (top-k) are ranked on the fitting rows.

Vote rules:
    mode_freq    most frequent class; ties go to the class that is more common in the fitting rows (the S3E5 rule:
                 their class weights 1.01-1.06 only break ties, in favour of the middle classes)
    mode_median  most frequent class; ties go to the tied class closest to the median vote
    median       median class over the models (an ordinal vote, not a mode)

Usage:  python src/mode_vote.py [--submit]      --submit only writes submissions/vote_top5.csv
Writes results/mode_vote_cv.csv (nested-CV QWK per voter) and results/mode_vote_agreement.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds, load_data, qwk,  # noqa: E402
                    write_submission)

OOF_DIR = ROOT / "oof"
RESULTS = ROOT / "results"

# Chosen a priori for model-family diversity (one or two per family), not by vote score.
DIVERSE = ["lgbm_reg", "cat_reg", "rf_clf", "ebm", "clm_steps", "ontram_hybrid_steps", "mlp_face", "naive_of",
           "of_qwk"]


def load_scores():
    out = {}
    for f in sorted(OOF_DIR.glob("*.npz")):
        d = np.load(f)
        if "oof_score" in d:
            out[f.stem] = d["oof_score"]
    return out


def vote(C, labels, rule, prior):
    """C: (n_rows, n_models) class labels. prior: class -> frequency in the fitting rows (tie-break)."""
    k = len(labels)
    codes = np.searchsorted(labels, C)
    counts = np.stack([(codes == j).sum(1) for j in range(k)], 1)  # (n, k)
    med = np.median(codes, 1)
    if rule == "median":
        return labels[np.round(med).astype(int)]  # odd/even: .5 rounds to even, fine for a tie
    top = counts == counts.max(1, keepdims=True)
    if rule == "mode_freq":
        key = np.where(top, np.array([prior[c] for c in labels])[None, :], -np.inf)
    else:  # mode_median
        key = np.where(top, -np.abs(np.arange(k)[None, :] - med[:, None]), -np.inf)
    return labels[key.argmax(1)]


def make_submission(name="vote_top5", k=5, rule="mode_freq"):
    """Test-set vote: cut points and the top-k ranking come from all OOF rows. Writes submissions/<name>.csv."""
    path = SUBMISSIONS / f"{name}.csv"
    if path.exists():
        raise SystemExit(f"{path} exists, not overwriting")
    train, test = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    cls, fit_qwk = {}, {}
    for m, s in load_scores().items():
        thr = fit_thresholds(y, s, labels)
        fit_qwk[m] = qwk(y, apply_thresholds(s, thr, labels))
        cls[m] = apply_thresholds(np.load(OOF_DIR / f"{m}.npz")["test_score"], thr, labels)
    top = sorted(cls, key=fit_qwk.get, reverse=True)[:k]
    prior = pd.Series(y).value_counts(normalize=True).to_dict()
    pred = vote(np.column_stack([cls[m] for m in top]), labels, rule, prior)
    write_submission(test[ID], pred, name)
    print("voters:", {m: round(float(fit_qwk[m]), 4) for m in top})
    print("test class counts:", pd.Series(pred).value_counts().sort_index().to_dict())


def main():
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    scores = load_scores()
    names = list(scores)
    print(f"{len(names)} models:", ", ".join(names))

    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))
    voters = {"all": None, "diverse": DIVERSE} | {f"top{k}": k for k in (3, 5, 7, 9, 15)}
    rules = ["mode_freq", "mode_median", "median"]
    res = {}  # (voter, rule) -> list of fold QWKs
    single = {m: [] for m in names}
    changed = {}  # voter -> share of held-out rows where mode_freq differs from lgbm_reg
    agree_sum = np.zeros((len(names), len(names)))

    for fi, (tr, va) in enumerate(outer):
        prior = pd.Series(y[tr]).value_counts(normalize=True).to_dict()
        cls_va, fit_qwk = {}, {}
        for m in names:
            s = scores[m]
            thr = fit_thresholds(y[tr], s[tr], labels)
            fit_qwk[m] = qwk(y[tr], apply_thresholds(s[tr], thr, labels))
            cls_va[m] = apply_thresholds(s[va], thr, labels)
            single[m].append(qwk(y[va], cls_va[m]))
        ranked = sorted(names, key=fit_qwk.get, reverse=True)
        M = np.column_stack([cls_va[m] for m in names])
        agree_sum += (M[:, :, None] == M[:, None, :]).mean(0)

        for vname, spec in voters.items():
            subset = names if spec is None else ranked[:spec] if isinstance(spec, int) else spec
            C = np.column_stack([cls_va[m] for m in subset])
            for rule in rules:
                pred = vote(C, labels, rule, prior)
                res.setdefault((vname, rule), []).append(qwk(y[va], pred))
                if rule == "mode_freq":
                    changed.setdefault(vname, []).append((pred != cls_va["lgbm_reg"]).mean())
        print(f"fold {fi + 1}: top5 on fitting rows = {ranked[:5]}")

    rows = [dict(method=f"vote:{v}:{r}", qwk_mean=np.mean(s), qwk_std=np.std(s),
                 differs_from_lgbm_reg=np.mean(changed[v]) if r == "mode_freq" else np.nan)
            for (v, r), s in res.items()]
    rows += [dict(method=f"single:{m}", qwk_mean=np.mean(s), qwk_std=np.std(s)) for m, s in single.items()]
    out = pd.DataFrame(rows).sort_values("qwk_mean", ascending=False).reset_index(drop=True)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "mode_vote_cv.csv", index=False)
    pd.DataFrame(agree_sum / len(outer), index=names, columns=names).to_csv(RESULTS / "mode_vote_agreement.csv")

    with pd.option_context("display.width", 200):
        print("\n" + out.head(30).to_string(index=False, float_format="%.4f"))
    A = agree_sum / len(outer)
    iu = np.triu_indices(len(names), 1)
    print(f"\nmean pairwise class agreement on held-out rows: {A[iu].mean():.3f} "
          f"(min {A[iu].min():.3f}, max {A[iu].max():.3f})")
    i = names.index("lgbm_reg")
    print("agreement with lgbm_reg:", {m: round(A[i, j], 3) for j, m in enumerate(names) if m in DIVERSE})


if __name__ == "__main__":
    make_submission() if "--submit" in sys.argv[1:] else main()
