"""Reduce the saved forecast scores to the averages and intervals quoted in the paper. Writes results/summary.json."""
import json, pickle, sys, zipfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd
import decide, inference as inf, model, universe
K, LV = 1e3, decide.LEVEL; load = lambda p: pickle.load(open(R / "data" / p, "rb"))
FULL = {"old": load("scores_2022_2024_60.pkl"), "new": load("confirmation/scores_60.pkl")}; Z = {}

# size gain and sign-flipping part for every baseline
rec = []
for p, (b, S, _) in FULL.items():
    for s in model.STAGES:
        x = inf.daily(b, S[s]); i = inf.draws(len(x)); m = {c: x[c].to_numpy()[i].mean(1) for c in ("size", "loss", "flip", "size_r2")}
        r = {"p": p, "s": s, "loss": x.loss.mean(), "size": K * x["size"].mean(), "pct": 200 * x["size"].mean() / x.loss.mean(), "flip": K * x.flip.mean(), "r2": K * x.size_r2.mean()}
        for c, v in (("size", K * m["size"]), ("pct", 200 * m["size"] / m["loss"]), ("flip", K * m["flip"]), ("r2", K * m["size_r2"])):
            r[c + "L"], r[c + "U"] = decide.band(v, LV)
        rec.append(r)
T = pd.DataFrame(rec).set_index(["p", "s"]); Z["baselines"] = rec
for p, f in (("old", "2022_2024/hypotheses.json"), ("new", "confirmation/hypotheses.json")):
    h = json.loads((R / "results" / f).read_text()); h = h.get("primary", h); assert np.isclose(T.loc[(p, "time"), "size"], h["size_time"]["estimate_e3"])

# the two samples
qv = universe.daily_volume(R / "data/raw/1d", "2026-09-30"); Z["samples"] = {}
for p, (b, _, _) in FULL.items():
    end = [(qv[s] > 0)[lambda v: v].index.max() for s in set(b.asset)]; az = b.z.abs()
    Z["samples"][p] = dict(days=b.day.nunique(), contracts=b.asset.nunique(), stopped=sum(e < pd.Timestamp("2026-09-29") for e in end), rows=len(b), hours=b.hour.nunique(),
                           vol=1e4 * np.sqrt(b.y60).median(), z=az.median(), strong=100 * (az >= 1.5).mean())

# other horizons
rec = []; X = pd.read_csv(R / "results/confirmation/exploratory_horizons.csv")
for hz in (15, 30, 60, 120, 240):
    b, S, _ = FULL["old"] if hz == 60 else load(f"scores_2022_2024_{hz}.pkl"); q = []
    for s in ("strong", "range"):
        x = inf.daily(b, S[s]); q += [K * x["size"].mean(), *(K * decide.band(x["size"].to_numpy()[inf.draws(len(x))].mean(1), LV)), 200 * x["size"].mean() / x.loss.mean()]
    for s in ("strong", "range"):
        if hz == 60: r = T.loc[("new", s)]; q += [r["size"], r["sizeL"], r["sizeU"], r["pct"]]
        else: r = X[(X.horizon == hz) & (X.baseline == s)].iloc[0]; q += [r["size"], r["size_L"], r["size_U"], r["size_pct"]]
    rec.append([hz] + q)
Z["horizons"] = rec

# trend strength
Z["strength"] = {}
for p, (b, S, _) in FULL.items():
    d = pd.DataFrame({"g": pd.cut(b.z.abs(), [0, .5, 1, 1.5, 2, np.inf], right=False), "t": S["time"]["size"], "r": S["range"]["size"]}); q = d.groupby("g", observed=True)
    Z["strength"][p] = {"n": list(100 * q.size() / len(d)), "t": list(K * q.t.mean()), "r": list(K * q.r.mean()), "ct": list(100 * q.t.sum() / d.t.sum())}

# single events: 10-11 October 2025, the largest hour of 2022-24, and Bitcoin on 10 October
b, S, _ = FULL["new"]; when = pd.Timestamp("2020-12-01") + pd.to_timedelta(b.hour, unit="h"); two = when.dt.strftime("%Y-%m-%d").isin(["2025-10-10", "2025-10-11"]); v = S["time"]["size"]
E = {"crash.hour": 100 * v[when == pd.Timestamp("2025-10-10 21:00")].sum() / v[two].sum(), "calm.strong": 100 * v[(b.z.abs() >= 1.5) & ~two].sum() / v[~two].sum()}
b, S, _ = FULL["old"]; v = S["range"]["size"]; i = v.idxmax(); assert b.asset[i] == "FILUSDT"; E["fil"] = 100 * v[i] / v.sum()
q = pd.read_csv(R / "data/raw/1d/BTCUSDT/BTCUSDT-1d-2025-10.zip"); q = q[pd.to_datetime(q.open_time, unit="ms") == "2025-10-10"].iloc[0]
E |= {"btc.close": 100 * (1 - q.close / q.open), "btc.low": 100 * (1 - q.low / q.open)}; Z["events"] = E
(R / "results/summary.json").write_text(json.dumps(Z, indent=1, default=lambda v: v.item())); print("results/summary.json written")
