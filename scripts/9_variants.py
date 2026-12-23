"""Ten contracts: how the size gain depends on choices the earlier preliminary run may have made differently."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, model, inference as inf
from panel import START
TEN = [t + "USDT" for t in "BTC ETH SOL BNB XRP ADA DOGE LINK LTC AVAX".split()]
mem = pd.DataFrame(True, index=range(49), columns=TEN); mem.iloc[0] = False
fr = {s: pd.read_pickle(R / f"data/features/{s}.pkl") for s in TEN}; d, _ = model.assemble(fr, mem)
d["one"] = 1.; d["absz"] = d.z.abs(); d["logq"] = np.log1p(d.q)
hd = pd.get_dummies(d.how % 24, prefix="h").iloc[:, 1:].astype(float); d = pd.concat([d, hd], axis=1)
pan = pd.get_dummies(d.a, prefix="a").astype(float); d = pd.concat([d, pan], axis=1)
y = np.log(d.y60.to_numpy()); Y = d.y60.to_numpy(); m = d.m.to_numpy(); ok = np.isfinite(y)
SETS = {"har": model.HAR, "strong": model.HAR + model.MORE + model.MARKET + list(hd), "range": model.HAR + model.MORE + model.MARKET + model.RANGE + list(hd)}
def fit(cols, rows_by, ref=None):
    out = np.full(len(d), np.nan)
    for idx in rows_by:
        X = d.loc[idx, cols].to_numpy(); yy, mm, Yi = y[idx], m[idx], Y[idx]
        for k in range(13, 49):
            tr, te = (mm < k) & np.isfinite(yy), mm == k
            b = np.linalg.lstsq(X[tr], yy[tr], rcond=None)[0]; c = np.mean(Yi[tr] * np.exp(-X[tr] @ b)); out[idx[te]] = np.exp(X[te] @ b) * c
    return out
allrows = [np.arange(len(d))]; each = [np.flatnonzero(d.a == i) for i in range(10)]; rec = []
te = ok & (m >= 13)
for est, rows, fe in (("pooled", allrows, list(pan)), ("asset by asset", each, ["one"])):
    for st, cols in SETS.items():
        v0 = fit(cols + fe, rows)
        for tr in (["q", "z"], ["q"], ["absz"], ["logq"]):
            v1 = fit(cols + fe + tr, rows); q0 = Y / v0
            x = inf.daily(d[te], pd.DataFrame({"g": .5 * (np.log(v0 / v1) + Y * (1 / v0 - 1 / v1)), "L": q0 - np.log(q0) - 1, "ms": (y - np.log(v0)) ** 2 - (y - np.log(v1)) ** 2, "M": (y - np.log(v0)) ** 2})[te])
            rec.append((est, st, "+".join(tr), 200 * x.g.mean() / x.L.mean(), 100 * x.ms.mean() / x.M.mean())); print(rec[-1], flush=True)
pd.DataFrame(rec, columns=["estimation", "baseline", "trend", "qlike_pct", "log_mse_pct"]).to_csv(R / "results/ten/variants.csv", index=False)
