"""Share of the total size gain by trend strength, with and without the single largest asset-hour."""
import pickle, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, inference as inf
b, S, _ = pickle.load(open(R / "data/est_all30_60.pkl", "rb")); g = pd.cut(b.z.abs(), [0, .5, 1, 1.5, 2, np.inf], right=False).astype(str); rec = []
for s in ("har", "strong", "range"):
    v = S[s]; i = v["size"].abs().idxmax(); print(s, "largest:", b.asset[i], pd.Timestamp("2020-12-01") + pd.Timedelta(hours=int(b.hour[i])), "share of total", round(v["size"][i] / v["size"].sum(), 3))
    k = b.index != i; x = inf.daily(b[k], v[k]); e, lo, hi, _ = inf.interval(x["size"]); print("   without it: %.2f%% of loss, size %.2f [%.2f, %.2f]" % (200 * e / x["loss"].mean(), 1e3 * e, 1e3 * lo, 1e3 * hi))
    for lev, idx in g[k].groupby(g[k]).groups.items():
        rec.append((s, lev, len(idx) / k.sum(), 1e3 * v["size"][idx].mean(), 200 * v["size"][idx].mean() / v["loss"][idx].mean(), v["size"][idx].sum() / v["size"][k].sum()))
t = pd.DataFrame(rec, columns="baseline strength share size pct contribution".split()); t.to_csv(R / "results/all30/strength_without_largest.csv", index=False); print(t.round(3).to_string())
