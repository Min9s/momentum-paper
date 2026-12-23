"""Slope of the next return on the past trend, from saved one-hour scores. Decides nothing.

Usage: 08_direction_slope.py {2022-24|rehearsal|confirmation}. Run the last one only after scripts/confirm.py has finished.

The next return is divided by the strong-baseline volatility forecast (v1, which includes the trend). The slope is
sum(z * e) / sum(z * z) over all contract-hours, the way the forecast mean is estimated. Basis points use two values
fixed from 2022-24: a typical trend |z| = 0.905 (root mean square) and the median hourly volatility in config/confirm.json.
"""
import json, pickle, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, decide, inference as inf
TYPICAL = .905
SCORES = {"2022-24": "data/scores_2022_2024_60.pkl", "rehearsal": "data/rehearsal/scores_60.pkl", "confirmation": "data/confirmation/scores_60.pkl"}
OUT = {"2022-24": "results/2022_2024", "rehearsal": "results/rehearsal", "confirmation": "results/confirmation"}

def slope(b, v, coef, keep=None):
    """Saved flip = e * b_mean * z, so z * e = flip / b_mean."""
    b_mean = b.m.map(coef[coef.stage == "range"].set_index("m").b_mean).to_numpy()
    assert np.isfinite(b_mean).all() and (b_mean != 0).all()
    d = pd.DataFrame({"ze": v.flip.to_numpy() / b_mean, "zz": b.z.to_numpy() ** 2})
    keep = np.ones(len(d), bool) if keep is None else keep
    t = d[keep].groupby(b.day.to_numpy()[keep]).sum(); i = inf.draws(len(t)); n, q = t.ze.to_numpy(), t.zz.to_numpy()
    lo, hi = decide.band(n[i].sum(1) / q[i].sum(1), decide.LEVEL); s = np.array([n.sum() / q.sum(), lo, hi])
    bp = CFG["median_hourly_vol_bp"]
    return {"slope": s.tolist(), "bp_at_typical_trend": (s * TYPICAL * bp).tolist(), "bp_at_z_2": (s * 2 * bp).tolist(), "days": len(t)}

if __name__ == "__main__":
    CFG = json.loads((R / "config/confirm.json").read_text()); kind = sys.argv[1]
    if kind == "confirmation" and not (R / OUT[kind] / "hypotheses.json").exists():
        sys.exit("The confirmatory run has not finished; nothing to compute.")
    b, S, coef = pickle.load(open(R / SCORES[kind], "rb"))
    day = (pd.Timestamp("2020-12-01") + pd.to_timedelta(b.day, unit="D")).dt.strftime("%Y-%m-%d"); seen = day.isin(CFG["exposed_days"]).to_numpy()
    out = {"level": decide.LEVEL, "typical_z": TYPICAL, "volatility_bp": CFG["median_hourly_vol_bp"], "all_days": slope(b, S["range"], coef)}
    if seen.any():
        out["without_exposed_days"] = slope(b, S["range"], coef, ~seen)
    (R / OUT[kind] / "slope.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
