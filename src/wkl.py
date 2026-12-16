"""E61: Weighted Kappa Loss (WKL; de la Torre, Puig & Valls 2018) as the training loss of the E18 MLP.

WKL is a differentiable QWK: with softmax probabilities p (batch x K), quadratic weights W_ij = (i-j)^2/(K-1)^2,
    N = sum_i sum_j W[c_i, j] p_ij                   (expected disagreement)
    D = sum_kj W_kj n_k m_j / B                      (disagreement expected by chance; n = true class counts, m = sum_i p_ij)
    WKL = log(N / D)  = log(1 - soft kappa)   (minimised)
Same network, preprocessing, optimiser, early stopping, nested-CV scoring and seeds as src/ordinal_losses.py, so the
rows are comparable with results/ordinal_losses_summary.csv (mse, ce, coral, sord, emd).
Variants: wkl (batch 512), wkl_b2048 (batch 2048; the batch estimates kappa, so a bigger one is less noisy),
wkl_ce (WKL + 0.5 * cross-entropy; WKL alone has weak gradients early on).

Writes results/wkl.csv (per seed) and results/wkl_summary.csv.  Usage: python src/wkl.py   (a few minutes on 28 cores)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURES, TARGET, apply_thresholds, fit_thresholds, folds, load_data, qwk  # noqa: E402
from ontram import Prep  # noqa: E402
from ordinal_losses import EPOCHS, K, LR, PATIENCE, RESULTS, SEEDS, WD, Net, outputs  # noqa: E402

VARIANTS = {"wkl": 512, "wkl_b2048": 2048, "wkl_ce": 512}


def wkl(logits, c):
    p = torch.softmax(logits, 1)
    j = torch.arange(K, dtype=torch.float32)
    W = (j[:, None] - j[None, :]) ** 2 / (K - 1) ** 2
    num = (W[c] * p).sum()
    n = torch.bincount(c, minlength=K).float()
    den = (n[:, None] * W * p.sum(0)[None, :]).sum() / len(c)
    return torch.log(num / den + 1e-9)


def loss_fn(name, out, c):
    if name == "wkl_ce":
        return wkl(out, c) + 0.5 * F.cross_entropy(out, c)
    return wkl(out, c)


def train_fold(name, X_tr, c_tr, X_va, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    batch = VARIANTS[name]
    prep = Prep(steps=True).fit(X_tr)
    Z, Zva = torch.from_numpy(prep.transform(X_tr)), torch.from_numpy(prep.transform(X_va))
    c = torch.from_numpy(c_tr.astype(np.int64))
    perm = rng.permutation(len(c))
    n_val = len(c) // 10
    va, tr = perm[:n_val], perm[n_val:]
    prior = np.bincount(c_tr, minlength=K) / len(c_tr)
    model = Net("ce", Z.shape[1], prior)  # K logits, bias at the log prior
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, bad, epochs = np.inf, None, 0, 0
    for epochs in range(1, EPOCHS + 1):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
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
        return (*outputs("ce", model(Zva)), epochs)


def main():
    t0 = time.time()
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    codes = np.searchsorted(labels, y)
    base = folds(y)
    outer = list(StratifiedKFold(5, shuffle=True, random_state=2026).split(X, y))
    jobs = [(n, s, f) for n in VARIANTS for s in SEEDS for f in range(len(base))]
    res = Parallel(n_jobs=min(len(jobs), 26))(
        delayed(train_fold)(n, X.iloc[base[f][0]], codes[base[f][0]], X.iloc[base[f][1]], s) for n, s, f in jobs)
    print(f"trained {len(jobs)} networks in {time.time() - t0:.0f}s")
    rows, ens = [], {n: np.zeros(len(y)) for n in VARIANTS}
    for name in VARIANTS:
        for seed in SEEDS:
            score, direct, ep = np.zeros(len(y)), np.zeros(len(y), int), []
            for (n, s, f), (sc, d, e) in zip(jobs, res):
                if n == name and s == seed:
                    score[base[f][1]], direct[base[f][1]] = sc, d
                    ep.append(e)
            ens[name] += score / len(SEEDS)
            q_cuts = [qwk(y[va], apply_thresholds(score[va] + labels[0], fit_thresholds(
                y[tr], score[tr] + labels[0], labels), labels)) for tr, va in outer]
            rows.append(dict(loss=name, seed=seed, qwk_cuts=np.mean(q_cuts),
                             qwk_direct=np.mean([qwk(y[va], labels[direct[va]]) for _, va in outer]),
                             accuracy_direct=(labels[direct] == y).mean(),
                             n_pred_extreme_direct=int(np.isin(labels[direct], [3, 4, 8]).sum()), epochs=np.mean(ep)))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "wkl.csv", index=False, float_format="%.5f")
    summary = out.groupby("loss", sort=False)[["qwk_cuts", "qwk_direct", "accuracy_direct", "n_pred_extreme_direct",
                                               "epochs"]].mean()
    summary["qwk_cuts_sd"] = out.groupby("loss", sort=False)["qwk_cuts"].std()
    summary["qwk_ensemble_10_seeds"] = [np.mean([qwk(y[va], apply_thresholds(ens[n][va] + labels[0], fit_thresholds(
        y[tr], ens[n][tr] + labels[0], labels), labels)) for tr, va in outer]) for n in summary.index]
    summary.to_csv(RESULTS / "wkl_summary.csv", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    print("reference (E18, results/ordinal_losses_summary.csv):")
    ref = pd.read_csv(RESULTS / "ordinal_losses_summary.csv", index_col=0)
    print(ref[["qwk_cuts", "qwk_direct", "accuracy_direct", "qwk_ensemble_10_seeds"]].round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
