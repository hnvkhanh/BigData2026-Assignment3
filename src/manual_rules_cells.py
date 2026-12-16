"""Generalises manual_rules_65.py: for every mistake cell (true t -> predicted c), re-label a wine S5 calls c as t when
k+ of the 10 non-alcohol features are outside the 5th-95th band of true-c wines (band from training folds only)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from tree_error_analysis import s5_oof  # noqa: E402
from alcohol_zone_chem import NOALC  # noqa: E402
from common import ROOT, TARGET, load_data, qwk  # noqa: E402

d = load_data()[0]
y = d[TARGET].to_numpy()
p = s5_oof(d, y, np.sort(np.unique(y)))
base = qwk(y, p)
cnt = {c: np.zeros(len(d), int) for c in np.unique(p)}      # features outside true-c band, per wine
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(d, y):
    for c in cnt:
        ref = d.iloc[a][y[a] == c]
        lo, hi = ref[NOALC].quantile(0.05), ref[NOALC].quantile(0.95)
        xb = d.iloc[b][NOALC]
        cnt[c][b] = ((xb < lo) | (xb > hi)).sum(axis=1).to_numpy()
rows = []
for c in sorted(cnt):
    on_c = p == c
    for t in np.sort(np.unique(y)):
        if t == c or ((y == t) & on_c).sum() < 15:
            continue
        for k in (3, 4, 5):
            m = on_c & (cnt[c] >= k)
            q = p.copy(); q[m] = t
            rows.append(dict(true=t, pred=c, cell_wines=int(((y == t) & on_c).sum()), k=k, flagged=int(m.sum()),
                             flagged_true_t=int((y[m] == t).sum()), flagged_true_c=int((y[m] == c).sum()),
                             share_t=(y[m] == t).mean() if m.any() else np.nan,
                             base_share_t=((y == t) & on_c).sum() / on_c.sum(), dQWK=qwk(y, q) - base))
r = pd.DataFrame(rows)
r.to_csv(ROOT / "results" / "manual_rules_cells.csv", index=False, float_format="%.6f")
print(f"S5 OOF QWK {base:.4f}")
print(r.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
