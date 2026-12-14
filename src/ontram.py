"""Ordinal neural network transformation models (ONTRAMs), following Kook, Herzog, Hothorn, Duerr & Sick (2022),
"Deep and interpretable regression models for ordinal outcomes", Pattern Recognition 122, 108263.

    P(Y <= y_k | x) = F_L( h(y_k | x) ),   F_L = standard logistic CDF
    loss = NLL = -mean log( F_L(h(y_k|x)) - F_L(h(y_{k-1}|x)) )                   (paper eq. 8)
    intercepts: theta_1 = g_1, theta_k = theta_1 + sum_{i<=k} exp(g_i)  (monotone)  (paper eq. 9)

Models (the paper's Table 2, wine part):
    ontram_si_ls    SI-LS_x   h = theta_k - x'beta                 proportional odds; beta = log odds-ratios
    ontram_gam      SI-CS*_x  h = theta_k - sum_j beta_j(x_j)      one small NN per feature ("ontram GAM")
    ontram_si_cs    SI-CS_x   h = theta_k - beta(x)                one NN shift over all features
    ontram_ci       CI_x      h = theta_k(x)                       complex intercept (most flexible)
    mcc             MCC       softmax + cross-entropy              unordered multi-class baseline

Semi-structured variants (the paper's interpretability / flexibility trade-off; WRITEUP E11, E12). s(x) holds the
0/1 indicators alcohol >= 10, 11, 12, entered as linear terms so each coefficient is a jump in log-odds:
    ontram_hybrid        h = theta_k - beta_alc(alcohol) - x_rest'b             shape network for alcohol only
    ontram_hybrid_steps  h = theta_k - beta_alc(alcohol) - x_rest'b - s(x)'d
    ontram_gam_steps     h = theta_k - sum_j beta_j(x_j) - s(x)'d

A positive shift moves probability to higher classes. As in the paper, every model is a deep ensemble: n_seeds
networks with different initialisations, whose predicted class distributions are averaged.

Usage:
    python src/ontram.py                        # CV all models -> oof/<name>.npz (picked up by ensemble.py)
    python src/ontram.py --models ontram_gam --force
    python src/ontram.py --report               # NLL / RPS / QWK of every probabilistic model in oof/
    python src/ontram.py --interpret            # both parts below
    python src/ontram.py --interpret base       # SI-LS coefficients vs statsmodels CLM, GAM shape plots
    python src/ontram.py --interpret alcohol    # alcohol curves with / without step terms, hybrid coefficients
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_models import LOG_FEATURES, OOF_DIR, run_cv  # noqa: E402
from common import (FEATURES, ROOT, SEED, STEP_NAMES, TARGET, alcohol_steps, apply_thresholds,  # noqa: E402
                    fit_thresholds, load_data, qwk)

# name -> (features that get their own shape network, add the alcohol step indicators as linear terms).
# Every input not in the first list enters linearly.
SEMI = {
    "ontram_hybrid": (["alcohol"], False),
    "ontram_hybrid_steps": (["alcohol"], True),
    "ontram_gam_steps": (FEATURES, True),
}
MODELS = ["ontram_si_ls", "ontram_gam", "ontram_si_cs", "ontram_ci", "mcc", *SEMI]
torch.set_num_threads(8)


def uses_steps(kind):
    return kind in SEMI and SEMI[kind][1]


# ---------------------------------------------------------------- preprocessing
class Prep:
    """log1p on skewed features, then standardise (statistics from the fitting rows only). With steps, the 0/1
    alcohol step indicators are appended as columns J..J+2, unstandardised."""

    def __init__(self, steps=False):
        self.steps = steps

    def fit(self, X):
        Z = self._log(X)
        self.mean, self.std = Z.mean(0), Z.std(0)
        return self

    @staticmethod
    def _log(X):
        Z = X.copy()
        for c in LOG_FEATURES:
            Z[c] = np.log1p(Z[c])
        return Z.to_numpy(dtype=np.float32)

    def transform(self, X):
        Z = (self._log(X) - self.mean) / self.std
        return np.hstack([Z, alcohol_steps(X)]) if self.steps else Z


# ---------------------------------------------------------------- model
def mlp(d_in, d_out, hidden=64, depth=2, dropout=0.1):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class FeatureNets(nn.Module):
    """J independent 1 -> H -> H -> 1 networks evaluated in one batched pass (the GAM complex shift)."""

    def __init__(self, J, H=16):
        super().__init__()
        def p(*shape, scale):
            return nn.Parameter(torch.randn(*shape) * scale)
        self.W1, self.b1 = p(J, 1, H, scale=1.0), p(J, H, scale=0.1)
        self.W2, self.b2 = p(J, H, H, scale=H ** -0.5), p(J, H, scale=0.1)
        self.W3 = p(J, H, 1, scale=0.1 * H ** -0.5)

    def contributions(self, x):  # (n, J) -> (n, J): beta_j(x_j)
        z = torch.relu(torch.einsum("nj,jih->njh", x, self.W1) + self.b1)
        z = torch.relu(torch.einsum("njh,jhk->njk", z, self.W2) + self.b2)
        return torch.einsum("njh,jho->njo", z, self.W3).squeeze(-1)

    def forward(self, x):
        return self.contributions(x).sum(1, keepdim=True)


class AdditiveShift(nn.Module):
    """beta(x) = sum_{j in nn_idx} beta_j(x_j) + x[lin_idx]'b: shape networks for some inputs, linear for the rest."""

    def __init__(self, nn_idx, lin_idx):
        super().__init__()
        self.nn_idx, self.lin_idx = list(nn_idx), list(lin_idx)
        self.nets = FeatureNets(len(self.nn_idx))
        self.linear = nn.Linear(len(self.lin_idx), 1, bias=False) if self.lin_idx else None

    def forward(self, x):
        out = self.nets(x[:, self.nn_idx])
        return out if self.linear is None else out + self.linear(x[:, self.lin_idx])


class Ontram(nn.Module):
    def __init__(self, kind, J, K, theta0):
        super().__init__()
        self.kind = kind
        g0 = torch.tensor(np.concatenate([[theta0[0]], np.log(np.diff(theta0))]), dtype=torch.float32)
        if kind == "mcc":
            self.net = mlp(J, K)
            return
        if kind == "ontram_ci":
            self.intercept = mlp(J, K - 1)
            with torch.no_grad():  # start at the marginal class distribution
                self.intercept[-1].weight.mul_(0.01)
                self.intercept[-1].bias.copy_(g0)
        else:
            self.gamma = nn.Parameter(g0)
        if kind in SEMI:
            nn_idx = [FEATURES.index(f) for f in SEMI[kind][0]]
            self.shift = AdditiveShift(nn_idx, [j for j in range(J) if j not in nn_idx])
            return
        self.shift = {"ontram_si_ls": lambda: nn.Linear(J, 1, bias=False),
                      "ontram_gam": lambda: FeatureNets(J),
                      "ontram_si_cs": lambda: mlp(J, 1),
                      "ontram_ci": lambda: None}[kind]()

    @staticmethod
    def thetas(g):  # (..., K-1) unconstrained -> increasing cut points
        return torch.cat([g[..., :1], g[..., :1] + torch.cumsum(torch.exp(g[..., 1:]), -1)], -1)

    def log_proba(self, x):
        if self.kind == "mcc":
            return torch.log_softmax(self.net(x), -1)
        theta = self.thetas(self.intercept(x)) if self.kind == "ontram_ci" else self.thetas(self.gamma).expand(len(x), -1)
        h = theta - (self.shift(x) if self.shift is not None else 0.0)
        cdf = torch.sigmoid(h)
        n = len(x)
        cdf = torch.cat([torch.zeros(n, 1), cdf, torch.ones(n, 1)], 1)
        return torch.log(torch.clamp(cdf[:, 1:] - cdf[:, :-1], min=1e-12))


# ---------------------------------------------------------------- training
HPARAMS = {  # lr, weight decay, max epochs
    "ontram_si_ls": (1e-2, 0.0, 200),
    "ontram_gam": (3e-3, 1e-4, 300),
    "ontram_si_cs": (1e-3, 1e-4, 200),
    "ontram_ci": (1e-3, 1e-4, 200),
    "mcc": (1e-3, 1e-4, 200),
    **{kind: (3e-3, 1e-4, 300) for kind in SEMI},  # same settings as the GAM
}


def train_one(kind, X, codes, K, theta0, seed, batch=512, patience=25):
    """Adam on the NLL. 10% of the fitting rows are held out for early stopping; the best epoch is restored."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = len(X) // 10
    va, tr = perm[:n_val], perm[n_val:]
    Xt, yt = torch.from_numpy(X), torch.from_numpy(codes)
    model = Ontram(kind, X.shape[1], K, theta0)
    lr, wd, epochs = HPARAMS[kind]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
            opt.zero_grad()
            loss = -model.log_proba(Xt[b]).gather(1, yt[b, None]).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = -model.log_proba(Xt[va]).gather(1, yt[va, None]).mean().item()
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def fit_ensemble(kind, X_tr, y_tr, labels, n_seeds):
    prep = Prep(steps=uses_steps(kind)).fit(X_tr)
    Z = prep.transform(X_tr)
    codes = np.searchsorted(labels, y_tr).astype(np.int64)
    K = len(labels)
    cum = np.cumsum(np.bincount(codes, minlength=K))[:-1] / len(codes)
    theta0 = np.log(cum / (1 - cum))  # logits of the marginal cumulative frequencies
    return prep, [train_one(kind, Z, codes, K, theta0, SEED + s) for s in range(n_seeds)]


def predict_proba(prep, members, X):
    x = torch.from_numpy(prep.transform(X))
    with torch.no_grad():
        return np.mean([m.log_proba(x).exp().numpy() for m in members], axis=0)


def make_fit(kind, n_seeds):
    def fit(X_tr, y_tr, X_list, labels):
        prep, members = fit_ensemble(kind, X_tr, y_tr, labels, n_seeds)
        out = []
        for X in X_list:
            p = predict_proba(prep, members, X)
            out.append((p @ labels.astype(float), p))
        return out
    return fit


# ---------------------------------------------------------------- evaluation of probabilistic predictions
def nll(proba, codes):
    return -np.mean(np.log(np.clip(proba[np.arange(len(codes)), codes], 1e-12, None)))


def rps(proba, codes):
    """Ranked probability score: mean over rows of sum_k (CDF_pred(k) - CDF_obs(k))^2 / (K-1)."""
    K = proba.shape[1]
    obs = (np.arange(K)[None, :] >= codes[:, None]).astype(float)
    return np.mean(((np.cumsum(proba, 1) - obs) ** 2)[:, :-1].sum(1) / (K - 1))


def report():
    train, _ = load_data()
    y = train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    codes = np.searchsorted(labels, y)
    rows = []
    for f in sorted(OOF_DIR.glob("*.npz")):
        d = np.load(f)
        if "oof_proba" not in d:
            continue
        p = d["oof_proba"]
        s = d["oof_score"]
        rows.append(dict(model=f.stem, nll=nll(p, codes), rps=rps(p, codes),
                         qwk_oof=qwk(y, apply_thresholds(s, fit_thresholds(y, s, labels), labels)),
                         acc_argmax=(p.argmax(1) == codes).mean()))
    res = pd.DataFrame(rows).sort_values("nll").reset_index(drop=True)
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_csv(ROOT / "results" / "proba_scores.csv", index=False)
    print("OOF scores of probabilistic models (nll, rps: lower is better; qwk_oof uses tuned cut points, optimistic)")
    print(res.to_string(index=False, float_format="%.4f"))


# ---------------------------------------------------------------- interpretation
def interpret(n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import StandardScaler
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    out_dir = ROOT / "figures" / "ontram"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) SI-LS ontram vs classical proportional odds model (paper Fig. 8C): same model, two fitting methods
    prep, members = fit_ensemble("ontram_si_ls", X, y, labels, n_seeds)
    beta_nn = np.array([m.shift.weight.detach().numpy().ravel() for m in members])
    Z = prep.transform(X)
    sc = StandardScaler().fit(Z)  # Z is already standardised; keeps the CLM on exactly the same inputs
    clm = OrderedModel(np.searchsorted(labels, y), sc.transform(Z), distr="logit").fit(method="bfgs", maxiter=3000, disp=False)
    beta_clm = np.asarray(clm.params[:len(FEATURES)])
    se_clm = np.asarray(clm.bse[:len(FEATURES)])
    coefs = pd.DataFrame({"beta_ontram_mean": beta_nn.mean(0), "beta_ontram_sd_over_seeds": beta_nn.std(0),
                          "beta_clm": beta_clm, "clm_ci_low": beta_clm - 1.96 * se_clm,
                          "clm_ci_high": beta_clm + 1.96 * se_clm, "odds_ratio_per_sd": np.exp(beta_nn.mean(0))},
                         index=FEATURES).sort_values("beta_clm", key=np.abs, ascending=False)
    coefs.to_csv(ROOT / "results" / "ontram_si_ls_coefs.csv", float_format="%.4f")
    print("SI-LS ontram vs statsmodels CLM (log odds-ratio per 1 SD of the log/standardised feature):")
    print(coefs.round(3).to_string())

    # 2) ontram GAM shape functions (paper Fig. 9): beta_j(x_j) per feature, one line per ensemble member
    prep, members = fit_ensemble("ontram_gam", X, y, labels, n_seeds)
    Z = prep.transform(X)
    grid_q = np.linspace(0.005, 0.995, 200)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), sharey=True)
    rng_rows = []
    for j, (ax, f) in enumerate(zip(axes.flat, FEATURES)):
        xg = np.quantile(X[f], grid_q)
        zg = np.quantile(Z[:, j], grid_q).astype(np.float32)
        curves = []
        for m in members:
            inp = torch.zeros(len(zg), len(FEATURES))
            inp[:, j] = torch.from_numpy(zg)
            with torch.no_grad():
                c = m.shift.contributions(inp)[:, j].numpy()
                full = m.shift.contributions(torch.from_numpy(Z))[:, j].numpy()
            curves.append(c - full.mean())  # centred: 0 = average wine
        curves = np.array(curves)
        for c in curves:
            ax.plot(xg, c, color="#84b9f3", linewidth=1, alpha=0.8)
        ax.plot(xg, curves.mean(0), color="#0e3d7e", linewidth=2)
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.set_title(f, loc="left", fontsize=10, color="#191919")
        ax.grid(color="#e7e7e7", linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        rng_rows.append(dict(feature=f, effect_range=curves.mean(0).max() - curves.mean(0).min()))
    axes.flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("log odds-ratio  beta_j(x_j)")
    fig.suptitle("ontram GAM (SI-CS*): effect of each feature on the log-odds of a higher quality class\n"
                 f"light lines = {n_seeds} ensemble members, dark = their mean, 0 = average wine; x from 0.5% to 99.5% quantile",
                 x=0.01, ha="left", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(out_dir / "gam_shapes.png", dpi=150)
    plt.close(fig)
    rr = pd.DataFrame(rng_rows).sort_values("effect_range", ascending=False)
    rr.to_csv(ROOT / "results" / "ontram_gam_effect_range.csv", index=False, float_format="%.4f")
    print("\nontram GAM: range of each feature's log odds-ratio curve (max - min over the 0.5-99.5% quantiles):")
    print(rr.round(3).to_string(index=False))
    print("wrote", out_dir / "gam_shapes.png")


def alcohol_curve(shift_fn, X, grid):
    """Effect of alcohol alone in an additive model, in log-odds: the shift with every other feature held at one
    wine, as alcohol moves along the grid (the step indicators follow alcohol). 0 = average training wine."""
    def at(values):
        Xr = X.iloc[np.zeros(len(values), dtype=int)].reset_index(drop=True)
        Xr["alcohol"] = values
        return shift_fn(Xr)
    return at(grid) - at(X["alcohol"].to_numpy()).mean()


def ontram_shift_fn(prep, members):
    def f(X):
        x = torch.from_numpy(prep.transform(X))
        with torch.no_grad():
            return np.mean([m.shift(x).numpy().ravel() for m in members], axis=0)
    return f


def interpret_alcohol(n_seeds):
    """Does a model need a step function for alcohol, and are the other features linear enough? Fits the GAM and
    hybrid ontrams with and without the step terms and the CLM with and without them, all on the full train set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from base_models import clm_design, fit_clm_model

    BLUE, ORANGE, AQUA, TEXT, TEXT_2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
    train, _ = load_data()
    X, y = train[FEATURES], train[TARGET].to_numpy()
    labels = np.sort(np.unique(y))
    others = [f for f in FEATURES if f != "alcohol"]
    lo, hi = np.quantile(X["alcohol"], [0.005, 0.995])
    grid = np.arange(np.floor(lo * 10) / 10, hi + 1e-9, 0.01)  # fine, so that a step shows as a vertical jump

    curves, coefs = {}, {}
    for steps in (False, True):
        sc, res = fit_clm_model(X, y, labels, steps, maxiter=3000)
        name = "clm_steps" if steps else "clm"
        p = 11 + 3 * steps
        beta, se = np.asarray(res.params[:p]), np.asarray(res.bse[:p])
        curves[name] = alcohol_curve(lambda Xd: clm_design(sc, Xd, steps) @ beta, X, grid)
        terms = FEATURES + (STEP_NAMES if steps else [])
        coefs[name] = pd.Series(beta, terms)
        coefs[name + "_ci_low"], coefs[name + "_ci_high"] = pd.Series(beta - 1.96 * se, terms), pd.Series(beta + 1.96 * se, terms)
    for kind in ["ontram_gam", "ontram_gam_steps", "ontram_hybrid", "ontram_hybrid_steps"]:
        prep, members = fit_ensemble(kind, X, y, labels, n_seeds)
        curves[kind] = alcohol_curve(ontram_shift_fn(prep, members), X, grid)
        if kind in SEMI and members[0].shift.linear is not None:
            shift = members[0].shift
            names = (FEATURES + (STEP_NAMES if uses_steps(kind) else []))
            terms = [names[j] for j in shift.lin_idx]
            w = np.array([m.shift.linear.weight.detach().numpy().ravel() for m in members])
            coefs[kind], coefs[kind + "_sd_over_seeds"] = pd.Series(w.mean(0), terms), pd.Series(w.std(0), terms)
        print(f"  fitted {kind}")

    table = pd.DataFrame(coefs).reindex(others + ["alcohol"] + STEP_NAMES)
    table.to_csv(ROOT / "results" / "ontram_hybrid_coefs.csv", float_format="%.4f")
    print("\nlinear terms (log odds-ratio per 1 SD of the log/standardised feature; per jump for the step terms):")
    print(table[[c for c in table.columns if not c.endswith(("_low", "_high", "_seeds"))]].round(3).to_string())
    pd.DataFrame({"alcohol": grid, **curves}).to_csv(ROOT / "results" / "alcohol_curves.csv", index=False, float_format="%.4f")

    # figure 1: the alcohol effect without and with the step terms
    out_dir = ROOT / "figures" / "ontram"
    out_dir.mkdir(parents=True, exist_ok=True)
    fam = [("ontram_gam", "ontram GAM: a network per feature", BLUE),
           ("ontram_hybrid", "ontram hybrid: a network for alcohol, linear for the rest", ORANGE),
           ("clm", "CLM: linear in every feature", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, suffix, sub in zip(axes, ["", "_steps"], ["without step terms", "with step terms alcohol >= 10, 11, 12"]):
        for base, label, color in fam:
            ax.plot(grid, curves[base + suffix], color=color, linewidth=2, label=label)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.grid(color=GRID, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(sub, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("alcohol (% vol)")
    axes[0].set_ylabel("effect on the log-odds of a higher class")
    fig.suptitle("Effect of alcohol in four interpretable ordinal models (0 = average wine)", x=0.01, y=0.99, ha="left",
                 fontsize=11, color=TEXT)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=3,
               frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out_dir / "alcohol_effect.png", dpi=150)
    plt.close(fig)

    # figure 2: the linear terms of the hybrid vs the CLM, both with the step terms
    rows = sorted(others, key=lambda f: -abs(table.loc[f, "clm_steps"])) + STEP_NAMES
    ypos = np.arange(len(rows))[::-1].astype(float)
    ypos[-3:] -= 0.6  # gap before the step terms
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    t = table.loc[rows]
    ax.errorbar(t.clm_steps, ypos + 0.14, xerr=[t.clm_steps - t.clm_steps_ci_low, t.clm_steps_ci_high - t.clm_steps],
                fmt="o", color=AQUA, ecolor=AQUA, elinewidth=1.5, markersize=6, label="CLM + steps (95% CI)")
    ax.errorbar(t.ontram_hybrid_steps, ypos - 0.14, xerr=t.ontram_hybrid_steps_sd_over_seeds, fmt="o", color=ORANGE,
                ecolor=ORANGE, elinewidth=1.5, markersize=6, label=f"ontram hybrid + steps (+/- 1 sd over {n_seeds} seeds)")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_yticks(ypos, rows)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("log odds-ratio for a higher class (per 1 SD; per jump for the step terms)")
    ax.set_title("Linear terms: ontram hybrid vs the classical CLM", loc="left", fontsize=11, color=TEXT, pad=34)
    ax.text(0, 1.015, "Alcohol itself is a network in the hybrid and linear in the CLM, so it is not shown. The hybrid's\n"
            "network takes part of each jump, so its step terms are smaller; the total effects agree (alcohol_effect.png).",
            transform=ax.transAxes, color=TEXT_2, fontsize=8)
    ax.legend(frameon=False, loc="upper right", labelcolor=TEXT_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "hybrid_coefs.png", dpi=150)
    plt.close(fig)
    print("wrote", out_dir / "alcohol_effect.png", "and", out_dir / "hybrid_coefs.png")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", type=int, default=5, help="deep-ensemble size per fold")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--interpret", nargs="?", const="all", choices=["base", "alcohol", "all"])
    args = ap.parse_args()

    if args.report:
        return report()
    if args.interpret:
        if args.interpret in ("base", "all"):
            interpret(args.seeds)
        if args.interpret in ("alcohol", "all"):
            interpret_alcohol(args.seeds)
        return

    train, test = load_data()
    X, y, X_test = train[FEATURES], train[TARGET].to_numpy(), test[FEATURES]
    labels = np.sort(np.unique(y))
    for name in args.models:
        if (OOF_DIR / f"{name}.npz").exists() and not args.force:
            print(f"{name:14s} cached, skipping")
            continue
        t0 = time.time()
        run_cv(name, make_fit(name, args.seeds), X, y, X_test, labels)
        print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
