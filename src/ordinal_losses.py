"""E18: ordinal loss functions for a neural network: CORAL, distance-aware NLL, EMD, against MSE and cross-entropy.

The model is the same for every loss, so only the loss changes: the ontram.py MLP (2 x 64 ReLU, dropout 0.1) on
ontram.py's preprocessing (log1p on skewed features, standardise, plus the 0/1 alcohol step indicators >= 10/11/12,
which a smooth network cannot easily build itself). AdamW (lr 1e-3, weight decay 1e-4), batch 512, up to 300
epochs, early stopping on 10% of the fitting rows with the training loss itself (patience 20).

K = 6 classes (quality 3..8), codes c = 0..5.
    mse       1 output s(x); loss (s - c)^2                                        score = s
    ce        K logits, softmax p; loss -log p_c (plain NLL, no notion of distance)  score = E[c] = sum_j j p_j
    coral     CORAL (Cao, Mirjalili & Raschka 2020): one output g(x) shared by K-1 binary tasks with their own
              biases, P(c > k) = sigmoid(g(x) + b_k); loss = sum_k BCE(1[c > k], P(c > k)). Shared g makes the
              cumulative probabilities rank-consistent.                            score = sum_k P(c > k)
    sord_t    distance-aware NLL (soft ordinal labels, SORD; Diaz & Marathe 2019): cross-entropy against
              q_j = softmax_j(-(j - c)^2 / t) instead of the one-hot label, so probability on a neighbouring class
              is penalised less than on a distant one. t = 0.5 and 1.                score = E[c]
    emd       squared Earth Mover's Distance (Hou, Yu & Samaras 2016): sum_k (CDF_p(k) - CDF_y(k))^2, the
              squared distance between predicted and true cumulative distributions. score = E[c]
    emd_ce    emd + 0.5 * ce (Hou et al. note pure EMD^2 trains poorly from scratch and mix it with CE)

Every model gives a continuous score. As for every other model in this repo, cut points are fitted for QWK on 4/5
of the OOF rows and scored on the other 1/5 (nested CV, outer seed 2026): `qwk_cuts`. `qwk_direct` is each loss's
own decision without cut points: round(s) for mse, argmax for the distribution losses, the number of P(c > k) > 0.5
for CORAL. 10 seeds x 5 base folds per loss; `ensemble` rows average the 10 seeds' scores (a deep
ensemble, as in ontram.py).

LightGBM check: SORD (t = 1) as a custom multiclass objective (gradient p - q, Hessian p(1 - p)) vs the same
objective with one-hot targets (= cross-entropy), LGBM_BASE with 600 trees, seeds 42/0/1, score = expected class.

Writes results/ordinal_losses_lgbm.csv, results/ordinal_losses.csv (per seed), ordinal_losses_summary.csv, figures/ordinal_losses/comparison.png.
Usage:  python src/ordinal_losses.py        (about 1 minute on 28 cores)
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
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LGBM_BASE  # noqa: E402
from common import FEATURES, ROOT, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402
from ontram import Prep, mlp  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "ordinal_losses"
SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
LOSSES = ["mse", "ce", "coral", "sord_0.5", "sord_1", "emd", "emd_ce"]
K = 6
LR, WD, EPOCHS, PATIENCE, BATCH = 1e-3, 1e-4, 300, 20, 512
BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#e7e7e7"


class Net(nn.Module):
    def __init__(self, loss, d_in, prior):
        super().__init__()
        self.loss = loss
        if loss == "mse":
            self.body = mlp(d_in, 1)
            with torch.no_grad():
                self.body[-1].bias.fill_(float(prior @ np.arange(K)))
        elif loss == "coral":
            self.body = mlp(d_in, 1)
            cum = np.cumsum(prior)[:-1]
            # b_k starts at the logit of the marginal P(c > k); the shared output has no bias of its own
            self.bias = nn.Parameter(torch.tensor(np.log((1 - cum) / cum), dtype=torch.float32))
            with torch.no_grad():
                self.body[-1].bias.zero_()
            self.body[-1].bias.requires_grad_(False)
        else:
            self.body = mlp(d_in, K)
            with torch.no_grad():
                self.body[-1].bias.copy_(torch.tensor(np.log(prior), dtype=torch.float32))

    def forward(self, x):
        out = self.body(x)
        if self.loss == "mse":
            return out[:, 0]
        if self.loss == "coral":
            return out + self.bias  # (n, K-1) logits of P(c > k)
        return out  # (n, K) class logits


def soft_targets(c, t):
    j = torch.arange(K, dtype=torch.float32)
    return torch.softmax(-((j[None, :] - c[:, None].float()) ** 2) / t, dim=1)


def emd2(logits, c):
    cdf_p = torch.cumsum(torch.softmax(logits, 1), 1)[:, :-1]
    cdf_y = (torch.arange(K - 1)[None, :] >= c[:, None]).float()
    return ((cdf_p - cdf_y) ** 2).sum(1).mean()


def loss_fn(name, out, c):
    if name == "mse":
        return F.mse_loss(out, c.float())
    if name == "ce":
        return F.cross_entropy(out, c)
    if name == "coral":
        target = (c[:, None] > torch.arange(K - 1)[None, :]).float()
        return F.binary_cross_entropy_with_logits(out, target, reduction="none").sum(1).mean()
    if name.startswith("sord"):
        t = float(name.split("_")[1])
        return -(soft_targets(c, t) * F.log_softmax(out, 1)).sum(1).mean()
    if name == "emd":
        return emd2(out, c)
    if name == "emd_ce":
        return emd2(out, c) + 0.5 * F.cross_entropy(out, c)
    raise ValueError(name)


def outputs(name, out):
    """(continuous score, direct class code) from the network output."""
    if name == "mse":
        s = out.numpy()
        return s, np.clip(np.rint(s), 0, K - 1).astype(int)
    if name == "coral":
        p_gt = torch.sigmoid(out).numpy()
        return p_gt.sum(1), (p_gt > 0.5).sum(1)
    p = torch.softmax(out, 1).numpy()
    return p @ np.arange(K), p.argmax(1)


def train_fold(name, X_tr, c_tr, X_va, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prep = Prep(steps=True).fit(X_tr)
    Z, Zva = torch.from_numpy(prep.transform(X_tr)), torch.from_numpy(prep.transform(X_va))
    c = torch.from_numpy(c_tr.astype(np.int64))
    perm = rng.permutation(len(c))
    n_val = len(c) // 10
    va, tr = perm[:n_val], perm[n_val:]
    prior = np.bincount(c_tr, minlength=K) / len(c_tr)
    model = Net(name, Z.shape[1], prior)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for epochs in range(1, EPOCHS + 1):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // BATCH)):
            opt.zero_grad()
            loss_fn(name, model(Z[b]), c[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(name, model(Z[va]), c[va]).item()
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return (*outputs(name, model(Zva)), epochs)


def sord_objective(t):
    """LightGBM multiclass objective: cross-entropy against soft ordinal targets (t = None: one-hot, plain CE)."""
    def obj(y_true, raw):
        raw = raw.reshape(len(y_true), K, order="F") if raw.ndim == 1 else raw
        p = np.exp(raw - raw.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        c = y_true.astype(int)
        q = np.eye(K)[c] if t is None else np.exp(-((np.arange(K)[None] - c[:, None]) ** 2) / t)
        q /= q.sum(1, keepdims=True)
        return p - q, np.maximum(p * (1 - p), 1e-6)
    return obj


def lgbm_check(X, y, labels, codes, base, outer):
    from lightgbm import LGBMClassifier
    rows = []
    for name, t in [("lgbm_ce", None), ("lgbm_sord_1", 1.0)]:
        for seed in SEEDS[:3]:
            score = np.zeros(len(y))
            for tr, va in base:
                m = LGBMClassifier(n_estimators=600, objective=sord_objective(t),
                                   **dict(LGBM_BASE, random_state=seed)).fit(X.iloc[tr], codes[tr])
                raw = m.predict(X.iloc[va], raw_score=True)
                p = np.exp(raw - raw.max(1, keepdims=True))
                score[va] = (p / p.sum(1, keepdims=True)) @ labels
            q = np.mean([qwk(y[va], apply_thresholds(score[va], fit_thresholds(y[tr], score[tr], labels), labels))
                         for tr, va in outer])
            rows.append(dict(loss=name, seed=seed, qwk_cuts=q))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    codes = np.searchsorted(labels, y)
    base = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))

    jobs = [(name, seed, f) for name in LOSSES for seed in SEEDS for f in range(len(base))]
    res = Parallel(n_jobs=min(len(jobs), 21))(
        delayed(train_fold)(name, X.iloc[base[f][0]], codes[base[f][0]], X.iloc[base[f][1]], seed)
        for name, seed, f in jobs)
    print(f"trained {len(jobs)} networks in {time.time() - t0:.0f}s")

    rows, ens = [], {}
    for name in LOSSES:
        ens[name] = np.zeros(len(y))
        for seed in SEEDS:
            score, direct, ep = np.zeros(len(y)), np.zeros(len(y), int), []
            for (n, s, f), (sc, d, e) in zip(jobs, res):
                if n == name and s == seed:
                    score[base[f][1]], direct[base[f][1]] = sc, d
                    ep.append(e)
            ens[name] += score / len(SEEDS)
            q_cuts = [qwk(y[va], apply_thresholds(score[va] + labels[0], fit_thresholds(
                y[tr], score[tr] + labels[0], labels), labels)) for tr, va in outer]
            q_direct = [qwk(y[va], labels[direct[va]]) for _, va in outer]
            rows.append(dict(loss=name, seed=seed, qwk_cuts=np.mean(q_cuts), qwk_direct=np.mean(q_direct),
                             accuracy_direct=(labels[direct] == y).mean(),
                             n_pred_extreme_direct=int(np.isin(labels[direct], [3, 4, 8]).sum()),
                             epochs=np.mean(ep), **{f"fold{i}": q for i, q in enumerate(q_cuts)}))
    out = pd.DataFrame(rows)
    ens_rows = []
    for name in LOSSES:
        q = [qwk(y[va], apply_thresholds(ens[name][va], fit_thresholds(y[tr], ens[name][tr], labels), labels))
             for tr, va in outer]
        ens_rows.append(dict(loss=name, qwk_ensemble=np.mean(q), **{f"fold{i}": v for i, v in enumerate(q)}))
    ens_df = pd.DataFrame(ens_rows).set_index("loss")
    ref = out[out.loss == "mse"].set_index("seed")["qwk_cuts"]
    out["vs_mse"] = out["qwk_cuts"] - out["seed"].map(ref)
    out.to_csv(RESULTS / "ordinal_losses.csv", index=False, float_format="%.5f")
    cols = ["qwk_cuts", "vs_mse", "qwk_direct", "accuracy_direct", "n_pred_extreme_direct", "epochs"]
    summary = out.groupby("loss", sort=False)[cols].mean()
    summary["qwk_cuts_sd"] = out.groupby("loss", sort=False)["qwk_cuts"].std()
    summary["seeds_better_than_mse"] = out.assign(b=out.vs_mse > 0).groupby("loss", sort=False)["b"].sum()
    summary["qwk_ensemble_10_seeds"] = ens_df["qwk_ensemble"]
    summary["ensemble_folds_better_than_mse"] = [
        int((ens_df.loc[n, [f"fold{i}" for i in range(5)]].to_numpy() >
             ens_df.loc["mse", [f"fold{i}" for i in range(5)]].to_numpy()).sum()) for n in summary.index]
    summary.to_csv(RESULTS / "ordinal_losses_summary.csv", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    plot(out)
    lg = lgbm_check(X, y, labels, codes, base, outer)
    lg.to_csv(RESULTS / "ordinal_losses_lgbm.csv", index=False, float_format="%.5f")
    print(lg.groupby("loss")["qwk_cuts"].agg(["mean", "std"]).round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


def plot(out):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    names = list(dict.fromkeys(out.loss))
    for i, n in enumerate(names):
        d = out[out.loss == n]
        ax.scatter(d.qwk_cuts, [i - 0.12] * len(d), color=BLUE, s=36, edgecolor="white", lw=1.5, zorder=3,
                   label="with QWK-fitted cut points" if i == 0 else None)
        ax.scatter(d.qwk_direct, [i + 0.12] * len(d), color=ORANGE, s=36, edgecolor="white", lw=1.5, zorder=3,
                   label="the loss's own decision (argmax / round / count)" if i == 0 else None)
    ax.axvline(0.4197, color=INK, lw=1.5, ls="--")
    ax.text(0.4197, 1.01, "lgbm_reg (6 seeds)", fontsize=8, ha="right", va="bottom", color="#5c5c5c",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("nested-CV QWK (one dot per seed)")
    ax.set_title("E18: same MLP, different loss", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
