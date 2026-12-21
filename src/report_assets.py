"""Assets for REPORT.md: one like-for-like ablation of the final model (S5), the framework figure, the case study.

Ablation: the E52 protocol (outer StratifiedKFold(5), seeds 2026-2028 = 15 folds; cut points fitted on 4-fold inner OOF
scores with fit_thresholds_cd). Every variant changes one thing about S5 and sees the same folds.

Usage:  .venv/Scripts/python src/report_assets.py [--skip-ablation]
Writes results/report_ablation{,_folds}.csv, results/report_case_study.csv, figures/report/{framework,ablation,case_study}.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alcohol_search import Iso  # noqa: E402
from alcohol_tree import ALC_GRID, select_tree  # noqa: E402
from base_models import LGBM_BASE  # noqa: E402
from common import (FEATURES, ID, ROOT, SUBMISSIONS, TARGET, apply_thresholds, fit_thresholds,  # noqa: E402
                    fit_thresholds_cd, load_data, qwk)

RESULTS, FIG = ROOT / "results", ROOT / "figures" / "report"
BLUE, DARK, ORANGE, TEXT, TEXT_2, GRID = "#257de0", "#0e3d7e", "#eb6834", "#191919", "#666666", "#e7e7e7"
CLASS_COL = {3: "#a82329", 4: "#e0524a", 5: "#f19d92", 6: "#84b9f3", 7: "#257de0", 8: "#0e3d7e"}
ALC, NO_ALC = ["alcohol"], [f for f in FEATURES if f != "alcohol"]
CASES = [16501, 23540, 18304]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
                     "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False})


def tree(depth=3, leaf=100):
    return lambda: DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=42)


# name -> (group, model factory, columns)
SCORERS = {
    "Full model (S5)": ("final", tree(), ALC),
    "All 11 features": ("features", tree(), FEATURES),
    "Alcohol + pH": ("features", tree(), ["alcohol", "pH"]),
    "Alcohol + total SO2": ("features", tree(), ["alcohol", "total sulfur dioxide"]),
    "No alcohol (other 10 features)": ("features", tree(), NO_ALC),
    "Depth 1 (2 leaves)": ("tree", tree(1), ALC),
    "Depth 2 (4 leaves)": ("tree", tree(2), ALC),
    "Depth 4": ("tree", tree(4), ALC),
    "Unlimited depth, min leaf 1": ("tree", tree(None, 1), ALC),
    "Monotone staircase (isotonic)": ("tree", lambda: Iso(cap=None), ALC),
    "LightGBM, all 11 features": ("reference", lambda: LGBMRegressor(n_estimators=800, **LGBM_BASE), FEATURES),
}


def ablation():
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    rows = []
    for seed in (2026, 2027, 2028):
        for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y), 1):
            X, yt, V = train.iloc[tr].reset_index(drop=True), y[tr], train.iloc[va]

            def add(group, name, pred):
                rows.append(dict(seed=seed, fold=k, group=group, variant=name, qwk=qwk(y[va], pred),
                                 accuracy=(y[va] == pred).mean()))

            inner = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(X, yt))
            for name, (group, make, cols) in SCORERS.items():
                s = np.zeros(len(tr))
                for a, b in inner:
                    s[b] = make().fit(X.iloc[a][cols], yt[a]).predict(X.iloc[b][cols])
                sv = make().fit(X[cols], yt).predict(V[cols])
                pred = apply_thresholds(sv, fit_thresholds_cd(yt, s, labels), labels)
                add(group, name, pred)
                if group == "final":
                    add("decision", "Round to nearest class", np.clip(np.rint(sv), 3, 8).astype(int))
                    add("decision", "Nelder-Mead cut points only", apply_thresholds(sv, fit_thresholds(yt, s, labels), labels))
                    add("decision", "Never predict 8 (8 -> 7)", np.minimum(pred, 7))
            clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42).fit(X[ALC], yt)
            add("decision", "Classification tree (majority class)", clf.predict(V[ALC]))
    folds = pd.DataFrame(rows)
    folds.to_csv(RESULTS / "report_ablation_folds.csv", index=False, float_format="%.6f")
    w = folds.pivot_table(index=["seed", "fold"], columns="variant", values="qwk")
    acc = folds.groupby("variant").accuracy.mean()
    base = w["Full model (S5)"]
    out = pd.DataFrame([dict(group=g, variant=v, qwk=w[v].mean(), sd=w[v].std(ddof=0), vs_full=(w[v] - base).mean(),
                             vs_full_sd=(w[v] - base).std(ddof=0), folds_better=int((w[v] > base + 1e-9).sum()),
                             folds_worse=int((w[v] < base - 1e-9).sum()), accuracy=acc[v])
                        for g, v in folds[["group", "variant"]].drop_duplicates().itertuples(index=False)])
    out.to_csv(RESULTS / "report_ablation.csv", index=False, float_format="%.6f")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def plot_ablation():
    d = pd.read_csv(RESULTS / "report_ablation.csv")
    order = ["final", "features", "tree", "decision", "reference"]
    title = {"final": "Final", "features": "Inputs", "tree": "Tree shape", "decision": "Decision step",
             "reference": "Black box"}
    fig, ax = plt.subplots(figsize=(9, 6))
    pos, y0 = [], 0
    for g in order:
        s = d[d.group == g].sort_values("qwk", ascending=False)
        ax.text(-0.335, y0, title[g], transform=ax.get_yaxis_transform(), va="center", fontweight="bold",
                fontsize=9.5, color=TEXT, ha="right")
        for _, r in s.iterrows():
            ax.barh(y0, r.qwk, height=0.62, color=DARK if g == "final" else BLUE)
            diff = "" if g == "final" else f"  ({r.vs_full:+.4f})"
            ax.text(max(r.qwk, 0) + 0.005, y0, f"{r.qwk:.4f}{diff}", va="center", fontsize=8.5, color=TEXT)
            pos.append((y0, r.variant))
            y0 += 1
        y0 += 0.5
    ax.set_yticks([p for p, _ in pos], [n for _, n in pos], color=TEXT, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("QWK, mean of 15 outer CV folds (in brackets: difference from the final model)")
    ax.set_title("Ablation of the final model: change one part at a time", loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set(xlim=(0, 120), ylim=(-5, 54))
    ax.axis("off")

    def box(x, y, w, h, head, body, fc, ec, hc=TEXT):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h - 2.8, head, ha="center", va="center", fontsize=10, fontweight="bold", color=hc)
        ax.text(x + w / 2, y + (h - 5) / 2, body, ha="center", va="center", fontsize=8.8, color=TEXT, linespacing=1.45)

    def arrow(p, q, c=DARK, ls="-"):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, ls=ls, shrinkA=0, shrinkB=0))

    L, M = "#eaf3fd", "#fdf0ea"
    ax.text(1, 51.5, "Prediction path: this is the whole submitted model", fontsize=10, color=DARK, fontweight="bold")
    xs, w = [1, 25.5, 50, 74.5, 99], 20
    stages = [("1. Input", "11 measurements\nper wine"),
              ("2. Select", "keep alcohol only"),
              ("3. Score", "regression tree\ndepth 3, 8 leaves,\nmin 100 wines per leaf\n→ mean quality"),
              ("4. Decide", "5 ordered cut points\nfitted to maximise QWK\non out-of-fold scores"),
              ("5. Output", "quality class\n(5, 6, 7 or 8)")]
    for x, (h, b) in zip(xs, stages):
        box(x, 30, w, 18, h, b, L, BLUE)
    for x in xs[:-1]:
        arrow((x + w, 39), (x + 24.5, 39))
    ax.text(1, -2.5, "Evidence and explanation: not used to compute a prediction", fontsize=10, color="#a8431a", fontweight="bold")
    box(1, 1, 44.5, 19, "Why alcohol only?",
        "LightGBM + TreeSHAP, EBM, permutation and\ndrop-column tests on all 11 features:\nalcohol has 67 % of SHAP importance, and the\nother ten give no reliable QWK gain", M, ORANGE)
    box(50, 1, 44.5, 19, "How is a prediction explained?",
        "the decision path: at most 3 alcohol comparisons\nthe leaf: mean quality and class mix of its wines\nthe cut point: how close the score is to the next class", M, ORANGE)
    arrow((35.5, 20), (35.5, 30), ORANGE, "--")
    arrow((60, 30), (60, 20), ORANGE, "--")
    arrow((84.5, 30), (84.5, 20), ORANGE, "--")
    fig.savefig(FIG / "framework.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def case_study():
    train, test = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    _, params, thr = select_tree(train[ALC], y, labels, 42, ALC_GRID)  # exactly src/alcohol_tree.py
    m = DecisionTreeRegressor(**params, random_state=42).fit(train[ALC], y)
    pred = apply_thresholds(m.predict(test[ALC]), thr, labels)
    sub = pd.read_csv(SUBMISSIONS / "alcohol_tree.csv").set_index(ID).loc[test[ID], TARGET].to_numpy()
    print(f"params {params}, cuts {np.round(thr, 3)}, test wines differing from S5: {(pred != sub).sum()}")
    leaf_train = m.apply(train[ALC])
    t = m.tree_
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    # wines 16501 and 18304 share a leaf, so the figure shows the first two; the CSV has all three
    names = []
    rows = []
    for i, wid in enumerate(CASES):
        x = test.loc[test[ID] == wid, ALC]
        a, leaf = float(x.alcohol.iloc[0]), m.apply(x)[0]
        nodes = list(m.decision_path(x).indices)
        vals = [t.value[n].ravel()[0] for n in nodes]
        conds = [f"alcohol {'≤' if a <= t.threshold[n] else '>'} {t.threshold[n]:.2f}" for n in nodes[:-1]]
        cls = int(apply_thresholds(np.array([vals[-1]]), thr, labels)[0])
        mix = [(y[leaf_train == leaf] == c).mean() for c in labels]
        rows.append(dict(id=wid, alcohol=a, path=" ; ".join(conds), node_means=" -> ".join(f"{v:.3f}" for v in vals),
                         predicted=cls, leaf_wines=int((leaf_train == leaf).sum()),
                         **{f"share_{c}": s for c, s in zip(labels, mix)}))
        if i > 1:
            continue
        col = [ORANGE, DARK][i]
        a1.plot(range(4), vals, "-o", color=col, lw=2, ms=8, mec="white", mew=1.5, zorder=3)
        for j, c in enumerate(conds, 1):
            up = i == 1
            a1.annotate(f"{c}\n{vals[j]:.2f} ({vals[j] - vals[j - 1]:+.2f})", (j, vals[j]), xytext=(0, 9 if up else -9),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=8.5, color=TEXT)
        a1.text(3.42, vals[-1], f"wine {wid}\n{a}% alcohol\n→ class {cls}", va="center", fontsize=9, color=TEXT, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=2))
        names.append(f"wine {wid}'s leaf\n({rows[-1]['leaf_wines']:,} wines)\npredicts {cls}")
        left = 0
        for c, s in zip(labels, mix):
            a2.barh(i, s, left=left, color=CLASS_COL[c], height=0.5, edgecolor="white", lw=1.2,
                    label=f"quality {c}" if i == 0 else None)
            if s >= 0.05:
                a2.text(left + s / 2, i, f"{s:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if c in (3, 4, 7, 8) else TEXT)
            left += s
    a1.annotate(f"all training wines\n{t.value[0].ravel()[0]:.2f}", (0, t.value[0].ravel()[0]), xytext=(0, -11),
                textcoords="offset points", ha="center", va="top", fontsize=8.5, color=TEXT)
    for v, lo in zip(thr, labels[:-1]):
        if lo >= 5:
            a1.axhline(v, color=TEXT_2, lw=0.8, ls="--", zorder=0)
            a1.text(-0.48, v + 0.015, f"cut {lo}|{lo + 1}", fontsize=8, color=TEXT_2)
    a1.set(xlim=(-0.5, 4.25), ylim=(5.1, 6.85), ylabel="mean quality of the training wines in the node")
    a1.set_xticks(range(4), ["start", "split 1", "split 2", "split 3 (leaf)"])
    a1.set_title("Decision path: how each answer moves the score", loc="left", fontsize=10.5, color=TEXT)
    a2.set_yticks(range(2), names, color=TEXT, fontsize=9)
    a2.set(ylim=(-0.5, 1.5), xlim=(0, 1))
    a2.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    a2.set_xlabel("actual quality of the training wines in the same leaf")
    a2.set_title("How sure can we be? The leaf's class mix", loc="left", fontsize=10.5, color=TEXT)
    a2.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(FIG / "case_study.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "report_case_study.csv", index=False, float_format="%.4f")
    print(r.T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ablation", action="store_true", help="redraw the figures from the saved ablation CSV")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if not args.skip_ablation:
        ablation()
    plot_ablation()
    framework()
    case_study()
