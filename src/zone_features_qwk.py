"""E51 in QWK: how much does each non-alcohol feature add when it re-predicts one confused alcohol zone?

E51 measured separation (AUC) feature by feature inside the zones of the alcohol tree. This turns it into the
competition metric. For each zone (z56, z10, z67, z78; see src/alcohol_zone_chem.py) and each feature set (each of the
10 non-alcohol features alone, and all 10 as in E50), a LightGBM regression (LGBM_BASE, 800 trees) trained on that
zone's training wines replaces the tree's leaf mean inside the zone. One extra variant uses pH alone in the three
zones that hold 6s and 7s (z10, z67, z78), the one consistent effect in E51.

Each variant has a shuffled control: the same zone scores permuted among the zone's wines (inner and outer), so the
spread of the scores is kept and their link to the wine is cut. The gain over the shuffle is what the feature itself
earns; the rest comes from spreading one leaf's wines over a cut point (E50).

Protocol (E38): outer StratifiedKFold(5) with seeds 2026-2028 = 15 folds; every variant refits its QWK cut points on
4-fold inner OOF scores.

With --confirm: only z78 with pH alone and with all 10, on five fresh outer seeds (2029-2033, 25 folds), to check the
best variant of the full grid away from the seeds it was picked on.

With --combined: every zone's best single feature of the full grid at once (z56 chlorides, z10 volatile acidity,
z67 residual sugar, z78 pH), against z78 pH alone, on the same fresh seeds 2029-2033: "apply all of it".

With --submit: the alcohol tree plus the pH rule (z78 re-predicted from pH alone), fitted on all of train, cut
points from 5-fold OOF scores (seed 42); writes submissions/alcohol_tree_ph.csv and compares it with S5.

With --vs-s5: the comparison the grid above misses. In most CV folds the alcohol tree's cut points give the 12-12.65 %
band class 7, while the final S5 tree gives it 8. On seeds 2029-2033 this scores the tree with the band set to all 8
(S5's rule), all 7, and split by the zone pH model at its training median (high score -> 8, low -> 7). Writes
results/zone_features_qwk_vs_s5_{folds,summary}.csv.

Usage:  .venv/Scripts/python src/zone_features_qwk.py [--confirm | --combined | --submit | --vs-s5]     (about 6 minutes; --confirm under a minute)
Writes results/zone_features_qwk_{folds,summary}.csv, or results/zone_features_qwk_confirm_{folds,summary}.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_zone_chem import NOALC, lgbm, tree, zone_of  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS = ROOT / "results"
OUTER_SEEDS = (2026, 2027, 2028)
ZONES = ["z56", "z10", "z67", "z78"]
FSETS = {f: [f] for f in NOALC} | {"all10": NOALC}
VARIANTS = {f"{z}|{fs}": [(z, fs)] for z in ZONES for fs in FSETS}
VARIANTS["z10+z67+z78|pH"] = [("z10", "pH"), ("z67", "pH"), ("z78", "pH")]


def scores(D, A, z, y, a, b, rng):
    """Tree scores for wines b, and for every (zone, feature set) the zone model's scores and a shuffled copy."""
    s = {"tree": tree().fit(A[a], y[a]).predict(A[b])}
    for zn in ZONES:
        za, zb = a[z[a] == zn], z[b] == zn
        perm = rng.permutation(zb.sum())
        for fs, cols in FSETS.items():
            v = lgbm().fit(D.loc[za, cols].to_numpy(), y[za]).predict(D.loc[b[zb], cols].to_numpy())
            s[(zn, fs)] = v
            s[(zn, fs, "shuf")] = v[perm]
    return s


def hybrid(s, z_b, parts, shuffled):
    h = s["tree"].copy()
    for zn, fs in parts:
        h[z_b == zn] = s[(zn, fs, "shuf") if shuffled else (zn, fs)]
    return h


def main(tag=""):
    t0 = time.time()
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    A = train[["alcohol"]].to_numpy()
    D = train[FEATURES]
    z = zone_of(A[:, 0])
    labels = np.sort(np.unique(y))
    keys = [(v, sh) for v in VARIANTS for sh in (False, True)]

    rows = []
    for seed in OUTER_SEEDS:
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y), 1):
            fs_ = seed * 10 + k
            rng = np.random.default_rng(fs_)
            ytr = y[tr]
            inner = {key: np.zeros(len(tr)) for key in keys}
            inner_tree = np.zeros(len(tr))
            for a, b in StratifiedKFold(4, shuffle=True, random_state=fs_).split(tr, ytr):
                s = scores(D, A, z, y, tr[a], tr[b], rng)
                inner_tree[b] = s["tree"]
                for v, sh in keys:
                    inner[(v, sh)][b] = hybrid(s, z[tr[b]], VARIANTS[v], sh)
            s = scores(D, A, z, y, tr, va, rng)
            yv = y[va]
            base = qwk(yv, apply_thresholds(s["tree"], fit_thresholds(ytr, inner_tree, labels), labels))
            for v, sh in keys:
                thr = fit_thresholds(ytr, inner[(v, sh)], labels)
                q = qwk(yv, apply_thresholds(hybrid(s, z[va], VARIANTS[v], sh), thr, labels))
                rows.append(dict(seed=seed, fold=k, variant=v, shuffled=sh, qwk=q, qwk_tree=base))
            print(f"  seed {seed} fold {k} ({time.time() - t0:.0f}s)", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / f"zone_features_qwk{tag}_folds.csv", index=False, float_format="%.6f")
    real = folds[~folds.shuffled].set_index(["variant", "seed", "fold"])
    shuf = folds[folds.shuffled].set_index(["variant", "seed", "fold"])
    d_tree = real.qwk - real.qwk_tree
    d_shuf = real.qwk - shuf.qwk
    g = pd.DataFrame({"d_tree": d_tree, "d_shuf": d_shuf, "qwk": real.qwk, "shuf_minus_tree": shuf.qwk - real.qwk_tree})
    summ = g.groupby(level="variant", sort=False).agg(
        qwk=("qwk", "mean"), gain_vs_tree=("d_tree", "mean"), gain_vs_tree_sd=("d_tree", lambda x: x.std(ddof=0)),
        folds_better=("d_tree", lambda x: int((x > 0).sum())), folds_worse=("d_tree", lambda x: int((x < 0).sum())),
        shuffled_vs_tree=("shuf_minus_tree", "mean"), feature_gain=("d_shuf", "mean"),
        feature_gain_sd=("d_shuf", lambda x: x.std(ddof=0)),
        feature_folds_better=("d_shuf", lambda x: int((x > 0).sum()))).reset_index()
    summ.insert(1, "zone", summ.variant.str.split("|").str[0])
    summ.insert(2, "features", summ.variant.str.split("|").str[1])
    summ["qwk_tree"] = folds.groupby(["seed", "fold"]).qwk_tree.first().mean()
    summ.to_csv(RESULTS / f"zone_features_qwk{tag}_summary.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(summ.drop(columns="variant").to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\ntree QWK {summ.qwk_tree.iloc[0]:.4f}; done in {time.time() - t0:.0f}s")


def vs_s5():
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    A = train[["alcohol"]].to_numpy()
    P = train[["pH"]].to_numpy()
    z = zone_of(A[:, 0]) == "z78"
    labels = np.sort(np.unique(y))
    rows = []
    for seed in (2029, 2030, 2031, 2032, 2033):
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(A, y), 1):
            s_in = np.zeros(len(tr))
            for a, b in StratifiedKFold(4, shuffle=True, random_state=seed * 10 + k).split(tr, y[tr]):
                s_in[b] = tree().fit(A[tr[a]], y[tr[a]]).predict(A[tr[b]])
            p = apply_thresholds(tree().fit(A[tr], y[tr]).predict(A[va]), fit_thresholds(y[tr], s_in, labels), labels)
            za, zb = tr[z[tr]], z[va]
            m = lgbm().fit(P[za], y[za])
            split = np.where(m.predict(P[va][zb]) > np.median(m.predict(P[za])), 8, 7)
            r = dict(seed=seed, fold=k, tree_band_class=int(np.bincount(p[zb]).argmax()), qwk_tree=qwk(y[va], p))
            for name, band in (("all8", 8), ("all7", 7), ("ph_split", split)):
                q = p.copy()
                q[zb] = band
                r[f"qwk_{name}"] = qwk(y[va], q)
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "zone_features_qwk_vs_s5_folds.csv", index=False, float_format="%.6f")
    summ = []
    for name in ("tree", "all7", "ph_split"):
        g = d[f"qwk_{name}"] - d.qwk_all8
        summ.append(dict(variant=name, qwk=d[f"qwk_{name}"].mean(), minus_all8=g.mean(), minus_all8_sd=g.std(ddof=0),
                         better=int((g > 0).sum()), worse=int((g < 0).sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "zone_features_qwk_vs_s5_summary.csv", index=False, float_format="%.6f")
    print(f"band all 8 (S5's rule): {d.qwk_all8.mean():.4f}; the CV tree gives the band class 8 in "
          f"{(d.tree_band_class == 8).sum()} of {len(d)} folds")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


def submit():
    """Alcohol tree + pH rule on all of train; prints the OOF QWK of both and the changes against S5."""
    from common import ID, SUBMISSIONS, write_submission
    train, test = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))

    def fit_score(tr_df, ytr, te_df):
        s = tree().fit(tr_df[["alcohol"]].to_numpy(), ytr).predict(te_df[["alcohol"]].to_numpy())
        z_tr, z_te = zone_of(tr_df.alcohol.to_numpy()) == "z78", zone_of(te_df.alcohol.to_numpy()) == "z78"
        h = s.copy()
        h[z_te] = lgbm().fit(tr_df.loc[z_tr, ["pH"]].to_numpy(), ytr[z_tr]).predict(te_df.loc[z_te, ["pH"]].to_numpy())
        return s, h

    oof_t, oof_h = np.zeros(len(y)), np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(train, y):
        oof_t[b], oof_h[b] = fit_score(train.iloc[a], y[a], train.iloc[b])
    thr_t, thr_h = fit_thresholds(y, oof_t, labels), fit_thresholds(y, oof_h, labels)
    print(f"OOF QWK: tree {qwk(y, apply_thresholds(oof_t, thr_t, labels)):.4f}, "
          f"tree + pH rule {qwk(y, apply_thresholds(oof_h, thr_h, labels)):.4f}")
    print("cut points, tree + pH rule:", np.round(thr_h, 3))
    _, h = fit_score(train, y, test)
    p = apply_thresholds(h, thr_h, labels)
    path = write_submission(test[ID], p, "alcohol_tree_ph")
    s5 = pd.read_csv(SUBMISSIONS / "alcohol_tree.csv").set_index(ID).loc[test[ID], TARGET].to_numpy()
    zt = zone_of(test.alcohol.to_numpy()) == "z78"
    print(f"wrote {path}; {int((p != s5).sum())} of {len(p)} test wines differ from S5 "
          f"({int((p != s5)[zt].sum())} of {int(zt.sum())} inside 12-12.65 %)")
    print("changes, S5 -> new:\n", pd.crosstab(s5[p != s5], p[p != s5], rownames=["S5"], colnames=["new"]))
    print("class counts, S5:", dict(zip(*np.unique(s5, return_counts=True))),
          "new:", dict(zip(*np.unique(p, return_counts=True))))


if __name__ == "__main__":
    if "--submit" in sys.argv:
        submit()
        sys.exit()
    if "--vs-s5" in sys.argv:
        vs_s5()
        sys.exit()
    if "--confirm" in sys.argv:
        OUTER_SEEDS, ZONES = (2029, 2030, 2031, 2032, 2033), ["z78"]
        FSETS = {"pH": ["pH"], "all10": NOALC}
        VARIANTS = {"z78|pH": [("z78", "pH")], "z78|all10": [("z78", "all10")]}
        main("_confirm")
    elif "--combined" in sys.argv:
        OUTER_SEEDS = (2029, 2030, 2031, 2032, 2033)
        best = {"z56": "chlorides", "z10": "volatile acidity", "z67": "residual sugar", "z78": "pH"}
        FSETS = {f: [f] for f in best.values()}
        VARIANTS = {"all4|best": list(best.items()), "z56+z10+z67|best": list(best.items())[:3],
                    "z78|pH": [("z78", "pH")]}
        main("_combined")
    else:
        main()
