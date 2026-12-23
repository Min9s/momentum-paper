"""Known-truth check: size only, direction only, neither. Usage: synthetic.py KIND SEED0 NSEEDS"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
import panel, model, inference as inf

def simulate(kind, seed, assets=8, days=540, gq=0.06, bm=0.05):
    """Hourly log variance follows a HAR-type recursion with a daily cycle; minutes are Gaussian in the hour."""
    g = np.random.default_rng(seed); H = days * 24
    lv = np.full((H, assets), np.log(2.5e-5)); R = np.zeros((H, 60, assets)); q = z = np.zeros(assets)
    rv1 = np.full(assets, np.log(2.5e-5)); hist = np.zeros((H, assets)); common = 0.
    oracle = []
    for t in range(H):
        d1 = np.log(np.mean(np.exp(hist[max(0, t - 24):t]), 0)) if t > 24 else rv1
        cyc = .3 * np.sin(2 * np.pi * (t % 24) / 24); common = .9 * common + .05 * g.normal()
        base = .25 * np.log(2.5e-5) + .4 * rv1 + .35 * d1 + cyc + common + .15 * g.normal(size=assets)
        lift = gq * (q - 1) if kind == "size" else 0.
        v = np.exp(np.clip(base + lift, -16, -5)); mu = bm * z * np.sqrt(v) if kind == "direction" else 0 * z
        x = mu / 60 + np.sqrt(v / 60) * (g.normal(size=(60, assets)))
        R[t] = x; r = x.sum(0)
        s5 = np.cumsum(np.vstack([np.zeros(assets), x]), 0); s5 = ((s5[5:] - s5[:-5]) ** 2).sum(0) * 12 / 56
        rv1 = np.log(np.maximum(s5, 1e-8)); hist[t] = rv1; z = r / np.sqrt(np.maximum(s5, 1e-8)); q = z ** 2
        if t > 24 * 200: oracle.append(np.mean((mu ** 2) / v / 2))
    out = {}
    for i in range(assets):
        c = np.exp(np.cumsum(R[:, :, i].ravel())) * 100; o = np.r_[100, c[:-1]]
        out["BTCUSDT" if i == 0 else f"A{i}"] = dict(h=np.maximum(o, c), l=np.minimum(o, c), c=c,
            qv=np.full(len(c), 1e4) * np.exp(g.normal(size=len(c))), n=np.full(len(c), 50.))
    return out, float(np.mean(oracle))

kind, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for seed in range(s0, s0 + n):
    raw, oracle = simulate(kind, seed)
    fr = {k: panel.features(a) for k, a in raw.items()}
    mem = pd.DataFrame(True, index=range(18), columns=list(fr))
    d, names = model.assemble(fr, mem)
    b, s, coef = model.run(d, len(names), stages=["har", "range"], first_test=7)
    row = {"kind": kind, "seed": seed, "oracle_direction": oracle * 1e3}
    for k, v in s.items():
        x = inf.daily(b, v)
        for c in ("size", "direction", "flip"):
            e, lo, hi, _ = inf.interval(x[c], B=2000); row[f"{k}_{c}"] = [round(1e3 * u, 3) for u in (e, lo, hi)]
        c = coef[coef.stage == k].iloc[-1]; row[k + "_b"] = [round(float(c.b_q), 4), round(float(c.b_z), 4), round(float(c.b_mean), 4)]
    print(json.dumps(row), flush=True)
