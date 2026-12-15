"""E42: Confidence-Aware Learning (Moon, Kim, Shin & Hwang, ICML 2020) on the alcohol-only tree and isotonic model.

CAL trains a classifier on   L = CE + lambda * CRL,   with the Correctness Ranking Loss
    CRL = mean over pairs (i, j) of max(0, -sign(c_i - c_j) * (kappa_i - kappa_j) + |c_i - c_j|)
kappa = confidence (max softmax probability), c_i = fraction of the training steps so far in which wine i was
classified correctly (argmax). Wines that are often right should get higher confidence than wines that are often
wrong. Pairs are formed as in the paper: each wine in a shuffled minibatch with its neighbour (torch.roll).

The correctness history needs iterative training, so neither a greedy sklearn tree nor PAV can take this loss. Both
models are therefore rebuilt as small gradient-trained classifiers with the same structure:
    tree      the E34 tree's leaves (DecisionTreeRegressor depth 3, min leaf 100, fitted on the training fold), with
              6 free class logits per leaf. With CE alone the optimum is the leaf class frequencies (= E39 tree_clf).
    monotone  the isotonic analogue: alcohol floored to 0.2, a score f(bin) that can only rise (cumulative softplus
              steps) up to the 12.65 % cap and a free value above it, and a cumulative-logit link
              P(c > k) = sigmoid(f - theta_k). With CE alone this is a monotone ordinal (isotonic-style) model.
Each is trained with CE only (lambda = 0) and with CAL (lambda = 0.5, 1 (the paper's default), 2). Adam lr 0.05 with
cosine decay to 0, batch 128, 30 epochs, full training set (the paper trains a fixed schedule too, no early stopping).

Metrics (E38 protocol, 15 outer folds, cut points fitted on 4-fold inner OOF expected-class scores):
    qwk_cuts     QWK of the expected class with nested cut points (the competition decision)
    qwk_direct   QWK of argmax
    aurc         area under the risk-coverage curve of argmax errors when wines are accepted in order of kappa
                 (lower = confidence ranks failures better; CAL's own target). Ties in kappa, which a piecewise
                 constant model has many of, are counted at their average position (exact expected value over
                 random tie orders).
    e_aurc       aurc minus the aurc of a perfect ranking of the same errors (excess AURC, as in the paper)
    nll          held-out cross-entropy (calibration)

Usage:  .venv/Scripts/python src/alcohol_cal.py      (about 2 minutes on many cores)
Writes results/alcohol_cal_{folds,summary}.csv and figures/alcohol_cal.png.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402
from torch.nn import functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, TARGET, apply_thresholds, fit_thresholds, load_data, qwk  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
OUTER_SEEDS = (2026, 2027, 2028)
LABELS = np.arange(3, 9)
K = len(LABELS)
BIN, CAP = 0.2, 12.65
LAMBDAS = (0.0, 0.5, 1.0, 2.0)
LR, BATCH, EPOCHS = 0.05, 128, 30
BLUE, RED, GREY, TEXT, GRID = "#257de0", "#dc3c3d", "#999999", "#191919", "#e7e7e7"


# ------------------------------------------------------------------------------------------------ models
class Structure:
    """Maps alcohol to a group index (tree leaf or alcohol bin) and builds the torch parameters."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, a, y):
        if self.kind == "tree":
            self.tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=42).fit(a[:, None], y)
            self.leaf_ids = np.unique(self.tree.apply(a[:, None]))
        else:
            self.bins = np.unique(np.floor(a[a <= CAP] / BIN + 1e-9) * BIN)
        return self

    def groups(self, a):
        if self.kind == "tree":
            return np.searchsorted(self.leaf_ids, self.tree.apply(a[:, None]))
        b = np.floor(a / BIN + 1e-9) * BIN
        g = np.clip(np.searchsorted(self.bins, b + 1e-9, side="right") - 1, 0, len(self.bins) - 1)
        return np.where(a > CAP, len(self.bins), g)  # the last group is "above the cap"

    def n_groups(self):
        return len(self.leaf_ids) if self.kind == "tree" else len(self.bins) + 1


class Net(torch.nn.Module):
    def __init__(self, kind, n_groups):
        super().__init__()
        self.kind = kind
        if kind == "tree":
            self.logits = torch.nn.Parameter(torch.zeros(n_groups, K))
        else:
            self.f0 = torch.nn.Parameter(torch.zeros(1))
            self.steps = torch.nn.Parameter(torch.full((n_groups - 2,), -3.0))  # n_bins - 1 non-negative steps
            self.top = torch.nn.Parameter(torch.zeros(1))  # free value above the cap
            self.t0 = torch.nn.Parameter(torch.tensor([-3.0]))
            self.gaps = torch.nn.Parameter(torch.zeros(K - 2))

    def log_proba(self, g):
        if self.kind == "tree":
            return F.log_softmax(self.logits[g], 1)
        f = torch.cat([self.f0, self.f0 + torch.cumsum(F.softplus(self.steps), 0), self.top])[g]
        theta = torch.cat([self.t0, self.t0 + torch.cumsum(F.softplus(self.gaps) + 1e-3, 0)])
        gt = torch.sigmoid(f[:, None] - theta[None, :])  # P(c > k), non-increasing in k
        cum = torch.cat([torch.ones_like(f)[:, None], gt, torch.zeros_like(f)[:, None]], 1)
        return torch.log((cum[:, :-1] - cum[:, 1:]).clamp_min(1e-6))


class CALModel:
    def __init__(self, kind, lam, seed=0):
        self.kind, self.lam, self.seed = kind, lam, seed

    def fit(self, a, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.s = Structure(self.kind).fit(a, y)
        g = torch.as_tensor(self.s.groups(a))
        t = torch.as_tensor(np.searchsorted(LABELS, y))
        self.net = Net(self.kind, self.s.n_groups())
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        n = len(y)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * max(1, n // BATCH))
        correct, seen = torch.zeros(n), torch.zeros(n)
        for _ in range(EPOCHS):
            for b in np.array_split(rng.permutation(n), max(1, n // BATCH)):
                b = torch.as_tensor(b)
                lp = self.net.log_proba(g[b])
                loss = F.nll_loss(lp, t[b])
                with torch.no_grad():  # the correctness history, updated as the wine is seen (as in the paper)
                    correct[b] += (lp.argmax(1) == t[b]).float()
                    seen[b] += 1
                if self.lam > 0:
                    c = correct[b] / seen[b]
                    kappa = lp.exp().max(1).values
                    c2, k2 = torch.roll(c, 1), torch.roll(kappa, 1)
                    loss = loss + self.lam * F.relu(-torch.sign(c - c2) * (kappa - k2) + (c - c2).abs()).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        return self

    def proba(self, a):
        with torch.no_grad():
            return self.net.log_proba(torch.as_tensor(self.s.groups(a))).exp().numpy().astype(float)


# ------------------------------------------------------------------------------------------------ metrics
def aurc(conf, err):
    """Expected AURC over random orders of tied confidences, and the excess over a perfect ranking."""
    n = len(err)
    order = np.argsort(-conf, kind="stable")
    conf, err = conf[order], err[order].astype(float)
    # within a tie group every position gets the group's mean error (expected value under random tie order)
    _, start, counts = np.unique(-conf, return_index=True, return_counts=True)
    e = err.copy()
    for s, c in zip(start, counts):
        e[s:s + c] = err[s:s + c].mean()
    risk = np.cumsum(e) / np.arange(1, n + 1)
    best = np.cumsum(np.sort(err)) / np.arange(1, n + 1)
    return risk.mean(), risk.mean() - best.mean()


def run_fold(kind, lam, a, y, tr, va, seed):
    atr, ytr = a[tr], y[tr]
    s = np.zeros(len(ytr))
    for i, (p, q) in enumerate(StratifiedKFold(4, shuffle=True, random_state=seed).split(atr, ytr)):
        s[q] = CALModel(kind, lam, seed + i).fit(atr[p], ytr[p]).proba(atr[q]) @ LABELS
    thr = fit_thresholds(ytr, s, LABELS)
    pr = CALModel(kind, lam, seed).fit(atr, ytr).proba(a[va])
    yv = y[va]
    arg = LABELS[pr.argmax(1)]
    au, eau = aurc(pr.max(1), arg != yv)
    return dict(model=kind, lam=lam, qwk_cuts=qwk(yv, apply_thresholds(pr @ LABELS, thr, LABELS)),
                qwk_direct=qwk(yv, arg), accuracy=(arg == yv).mean(), aurc=au, e_aurc=eau,
                nll=-np.log(pr[np.arange(len(yv)), np.searchsorted(LABELS, yv)].clip(1e-12)).mean(),
                mean_conf=pr.max(1).mean(), n_conf_levels=len(np.unique(pr.max(1).round(6))))


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    train, _ = load_data()
    a, y = train["alcohol"].to_numpy(float), train[TARGET].to_numpy()
    splits = [(seed, k, tr, va) for seed in OUTER_SEEDS
              for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(a, y), 1)]
    jobs = [(kind, lam, seed, k, tr, va) for kind in ["tree", "monotone"] for lam in LAMBDAS
            for seed, k, tr, va in splits]
    out = Parallel(n_jobs=-1)(delayed(run_fold)(kind, lam, a, y, tr, va, seed * 10 + k)
                              for kind, lam, seed, k, tr, va in jobs)
    folds = pd.DataFrame([dict(seed=j[2], fold=j[3], **o) for j, o in zip(jobs, out)])
    folds.to_csv(RESULTS / "alcohol_cal_folds.csv", index=False, float_format="%.6f")

    key = ["seed", "fold"]
    rows = []
    for (kind, lam), g in folds.groupby(["model", "lam"], sort=False):
        base = folds[(folds.model == kind) & (folds.lam == 0)].set_index(key)
        g = g.set_index(key)
        d = g.qwk_cuts - base.qwk_cuts
        rows.append(dict(model=kind, lam=lam, qwk_cuts=g.qwk_cuts.mean(), qwk_cuts_sd=g.qwk_cuts.std(ddof=0),
                         vs_ce=d.mean(), vs_ce_sd=d.std(ddof=0), folds_better=int((d > 1e-12).sum()),
                         folds_worse=int((d < -1e-12).sum()), qwk_direct=g.qwk_direct.mean(),
                         accuracy=g.accuracy.mean(), aurc=g.aurc.mean(), e_aurc=g.e_aurc.mean(),
                         e_aurc_vs_ce=(g.e_aurc - base.e_aurc).mean(), nll=g.nll.mean(), mean_conf=g.mean_conf.mean(),
                         n_conf_levels=g.n_conf_levels.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "alcohol_cal_summary.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (col, title) in zip(axes, [("vs_ce", "QWK (nested cut points) minus CE only"),
                                       ("e_aurc_vs_ce", "excess AURC minus CE only (lower = better)"),
                                       ("nll", "held-out cross-entropy")]):
        for kind, colr, off in [("tree", BLUE, -0.12), ("monotone", RED, 0.12)]:
            s = summ[summ.model == kind]
            ax.plot(np.arange(len(LAMBDAS)) + off, s[col], "o-", color=colr, label=kind)
            if col == "vs_ce":
                ax.errorbar(np.arange(len(LAMBDAS)) + off, s[col], yerr=s.vs_ce_sd, fmt="none", ecolor=GREY)
        ax.axhline(0, color=TEXT, lw=0.8) if col != "nll" else None
        ax.set_xticks(range(len(LAMBDAS)))
        ax.set_xticklabels([f"{v:g}" for v in LAMBDAS])
        ax.set_xlabel("CRL weight lambda (0 = CE only)")
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Confidence-Aware Learning (CE + Correctness Ranking Loss) on alcohol-only models (E42)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "alcohol_cal.png", dpi=150)
    plt.close(fig)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
