"""The three confirmatory hypotheses. All use simultaneous intervals: 1 - 0.05/3 two-sided each."""
import numpy as np, pandas as pd
import inference as inf
LEVEL = 1 - .05 / 3
K = 1e3

def series(b, S):
    """Daily means of the quantities the hypotheses use (log-score units)."""
    d = pd.DataFrame({f"{c}_{s}": S[s][c].to_numpy() for s in ("har", "time", "range") for c in ("size", "loss")})
    d["flip"], d["flip_skip"], d["direction"] = (S["range"][c].to_numpy() for c in ("flip", "flip_skip", "direction"))
    x = inf.daily(b, d)
    x["drop_time"], x["drop_har"] = x.size_time - x.size_range, x.size_har - x.size_range
    return x

def band(v, level):
    a = (1 - level) / 2
    return np.quantile(v, [a, 1 - a])

def evaluate(x, flip_threshold, level=LEVEL, B=5000, seed=1, block=7):
    """x: output of series(). flip_threshold: 2 * delta_D in log-score units."""
    i = inf.draws(len(x), B=B, seed=seed, block=block); m = {c: x[c].to_numpy()[i].mean(1) for c in x}; out = {"days": len(x), "level": level}
    for c in ("size_har", "size_time", "size_range", "drop_time", "drop_har", "flip", "flip_skip", "direction"):
        lo, hi = band(m[c], level); l5, h5 = band(m[c], .95)
        out[c] = {"estimate_e3": K * x[c].mean(), "interval_e3": [K * lo, K * hi], "interval95_e3": [K * l5, K * h5]}
    for s in ("har", "time"):
        r = 1 - m["size_range"] / m["size_" + s]
        out["absorbed_from_" + s] = {"estimate": 1 - x.size_range.mean() / x["size_" + s].mean(), "interval": band(r, level).tolist(),
                                     "interpretable": bool(band(m["size_" + s], level)[0] > 0)}
    for s in ("har", "time", "range"):
        out["size_pct_" + s] = {"estimate": 200 * x["size_" + s].mean() / x["loss_" + s].mean(),
                                "interval": band(200 * m["size_" + s] / m["loss_" + s], level).tolist()}
    out["flip_threshold_e3"] = K * flip_threshold
    out["a"] = bool(out["size_time"]["interval_e3"][0] > 0)
    out["b"] = bool(out["drop_time"]["interval_e3"][0] > 0)
    out["c"] = bool(out["flip"]["interval_e3"][1] < K * flip_threshold)
    out["all_three"] = out["a"] and out["b"] and out["c"]
    r = out["size_pct_range"]["interval"]
    out["residual_size_vs_1pct"] = "below 1%" if r[1] < 1 else "above 1%" if r[0] > 1 else "not separated from 1%"
    return out
