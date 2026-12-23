"""Appendix C: the earlier barrier forecasts, rescored after adding the strong volatility variables to both models.

This needs the code and prices of an earlier project that is not public, so it cannot be run from this repository alone.

Uses the earlier code and price files read-only (MOMENTUM_METHODS points to that folder). The unchanged model must
reproduce the published numbers first; the strong version is then computed once, whatever it shows.
"""
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[1]; OLD = Path(os.environ.get("MOMENTUM_METHODS", R.parent / "momentum-methods"))
sys.path[:0] = [str(R / "src"), str(OLD)]
import numpy as np, pandas as pd, barriers as old, common, panel, model
SHIFT = 31 * 1440                                    # the earlier clock starts on 2021-01-01, ours on 2020-12-01
if __name__ == "__main__":
    out = R / "results/barriers.json"
    if out.exists():
        sys.exit("already computed once; not repeated")
    ev = [old.events(i, common.load(s)) for i, s in enumerate(common.ASSETS)]
    e = {k: np.concatenate([x[k] for x in ev]) for k in ev[0]}
    first = old.summarize(old.forecasts(e)); pub = json.loads((OLD / "results/barriers.json").read_text())
    assert first["events"] == pub["events"] and np.isclose(first["brier"]["extended"], pub["brier"]["extended"], atol=1e-9)
    print("published numbers reproduced")
    raw = [panel.read_minutes(R / "data/raw/1m" / s) for s in common.ASSETS]
    every = np.arange(SHIFT, SHIFT + common.MINUTES)
    rv = {}
    for i, a in enumerate(raw):
        c = pd.Series(np.log(a["c"])).ffill().bfill().to_numpy(); p = np.r_[c[0], c]
        r = np.zeros(len(p)); r[5:] = (p[5:] - p[:-5]) ** 2 / 5; S = np.cumsum(r)
        for k, w in (("1h", 60), ("1d", 1440)):
            rv[k] = rv.get(k, 0) + np.log(np.maximum((S[every] - S[every - w + 4]) * w / (w - 4), panel.FLOOR)) / len(raw)
            if i == 0: rv["btc" + k] = np.log(np.maximum((S[every] - S[every - w + 4]) * w / (w - 4), panel.FLOOR))
    add = []
    for i, a in enumerate(raw):
        now = e["t"][e["asset"] == i] + old.WAIT
        q = panel.features(a, at=now + SHIFT); q["btc1h"], q["mkt1h"], q["mkt1d"] = rv["btc1h"][now], rv["1h"][now], rv["1d"][now]
        when = panel.START + pd.to_timedelta(now + SHIFT, unit="min"); how = when.day_of_week * 24 + when.hour
        add.append(np.c_[q[model.HAR + model.MORE + model.MARKET + model.RANGE].to_numpy(), np.eye(168)[how][:, 1:]])
    add = np.concatenate(add); assert np.isfinite(add).all()
    extra = e["extended"][:, e["base"].shape[1]:]
    e["base"] = np.c_[e["base"], add]; e["extended"] = np.c_[e["base"], extra]
    new = old.summarize(old.forecasts(e)); out.write_text(json.dumps({"published": pub, "strong": new}, indent=1))
    for n, r in (("published", pub), ("strong", new)):
        u = r["unknown_as_0"]; print(n, r["brier"], "common", u["all"]["common"], u["common_interval"], "flips", u["all"]["flips"], u["flips_interval"], {y: round(u[y]["common"], 6) for y in ("2022", "2023", "2024")})
