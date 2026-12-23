"""How much of the average size gain comes from a few days? Usage: 8_diagnose.py which"""
import sys, pickle
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, inference as inf
b, S, _ = pickle.load(open(R / f"data/est_{sys.argv[1]}_60.pkl", "rb")); K = 1e3; rows = []
for s, v in S.items():
    x = inf.daily(b, v); g, L = x["size"], x["loss"].mean(); o = g.abs().sort_values(ascending=False).index
    r = {"stage": s, "mean_%": 200 * g.mean() / L, "median_day": K * g.median(), "days_pos_%": 100 * (g > 0).mean()}
    for k in (1, 5, 10): r[f"drop{k}_%"] = 200 * g.drop(o[:k]).mean() / x["loss"].drop(o[:k]).mean()
    c = g.clip(*g.quantile([.01, .99])); r["winsor1_%"] = 200 * c.mean() / L; e, lo, hi, se = inf.interval(c); r["wins_L_%"], r["wins_U_%"] = 200 * lo / L, 200 * hi / L
    rows.append(r); top = [(str(pd.Timestamp("2020-12-01") + pd.Timedelta(days=int(d)))[:10], round(K * g[d], 1)) for d in o[:6]]; print(s, top)
T = pd.DataFrame(rows); T.to_csv(R / f"results/{sys.argv[1]}/concentration.csv", index=False); print(T.round(3).to_string())
