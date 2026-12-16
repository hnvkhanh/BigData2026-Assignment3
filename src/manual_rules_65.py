"""Manual-rule experiment on S5's 6 -> 5 mistakes: a wine S5 calls 5 is re-labelled 6 if it matches any rule.

Rules come from the E53 follow-up (features outside the 5th-95th band of true-5 wines that occur together). Band edges
are the 5th/95th percentile of true-5 wines, computed on the training folds only. Rule choice itself was made by
looking at all of train, so the numbers are still optimistic.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from tree_error_analysis import s5_oof  # noqa: E402
from alcohol_zone_chem import NOALC  # noqa: E402
from common import ROOT, TARGET, load_data, qwk  # noqa: E402

FA, VA, CA, RS, CH, FS, TS, DE, PH, SU = ("fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides",
                                          "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates")


def rules(lo, hi, x):
    L = lambda f: x[f] < lo[f]
    H = lambda f: x[f] > hi[f]
    return {
        "R1 fixed acidity & citric acid both high": H(FA) & H(CA),
        "R2 fixed acidity & citric acid both low": L(FA) & L(CA),
        "R3 free & total SO2 both high": H(FS) & H(TS),
        "R4 free & total SO2 both low": L(FS) & L(TS),
        "R5 fixed acidity high & pH low": H(FA) & L(PH),
        "R6 volatile acidity high & citric acid low": H(VA) & L(CA),
        "R7 citric acid & density both high": H(CA) & H(DE),
    }


def main():
    d = load_data()[0]
    y = d[TARGET].to_numpy()
    p = s5_oof(d, y, np.sort(np.unique(y)))
    flags = {}
    cnt = pd.Series(0, index=d.index)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(d, y):
        ref = d.iloc[a][y[a] == 5]
        lo, hi = ref.quantile(0.05), ref.quantile(0.95)
        xb = d.iloc[b]
        cnt.iloc[b] = sum(((xb[f] < lo[f]) | (xb[f] > hi[f])).astype(int).to_numpy() for f in NOALC)
        for k, v in rules(lo, hi, xb).items():
            flags.setdefault(k, pd.Series(False, index=d.index))
            flags[k].iloc[b] = v.to_numpy()
    F = pd.DataFrame(flags)
    for k in (2, 3, 4, 5):
        F[f"{k}+ features outside the band"] = cnt >= k
    base = qwk(y, p)
    is5 = p == 5
    print(f"S5 OOF QWK {base:.4f}; predicted 5: {is5.sum()} wines, true 6 share {(y[is5] == 6).mean():.3f}, "
          f"true 5 share {(y[is5] == 5).mean():.3f}")
    rows = []
    for name, m in list(F.items()) + [("ANY of R1-R7", F[[c for c in F if c.startswith("R")]].any(axis=1))]:
        m = m.to_numpy() & is5
        q = p.copy(); q[m] = 6
        rows.append(dict(rule=name, flagged=int(m.sum()), true6=int((y[m] == 6).sum()), true5=int((y[m] == 5).sum()),
                         true_le4=int((y[m] <= 4).sum()), true7p=int((y[m] >= 7).sum()),
                         share6=(y[m] == 6).mean() if m.any() else np.nan, dQWK=qwk(y, q) - base))
    r = pd.DataFrame(rows)
    print(r.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    r.to_csv(ROOT / "results" / "manual_rules_65.csv", index=False, float_format="%.6f")


main()
