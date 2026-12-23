"""Hourly forecasting panel from one-minute bars. Everything at hour t uses bars closed by t."""
import zipfile
import numpy as np, pandas as pd

START, END = pd.Timestamp("2020-12-01"), pd.Timestamp("2025-01-01")
HORIZONS = (15, 30, 60, 120, 240)
FLOOR = 1e-8                       # variance floor: (1 bp)^2
WEEK = 7 * 1440
COL = ["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "x"]
HAR = ["rv1h", "rv1d", "rv1w"]
MORE = ["rv15", "rv4h", "neg1h", "neg1d", "lev1d", "lev1w", "jump1h", "jump1d", "volume", "count"]
RANGE = ["range1h", "range4h", "range1d"]
MARKET = ["btc1h", "mkt1h", "mkt1d"]

def read_minutes(folder, start=START, end=END):
    n = int((end - start) / pd.Timedelta(minutes=1))
    a = {k: np.full(n, np.nan) for k in ("h", "l", "c", "qv", "n")}
    for f in sorted(folder.glob("*.zip")):
        d = pd.read_csv(zipfile.ZipFile(f).open(f.name[:-4] + ".csv"), header=None, names=COL, dtype=str)
        d = d[d.t != "open_time"].astype(float)
        d.loc[d.t > 1e14, "t"] /= 1000                 # some archives switched to microseconds
        i = ((d.t.to_numpy() - start.timestamp() * 1000) // 60000).astype(int)
        ok = (i >= 0) & (i < n)
        for k in a:
            a[k][i[ok]] = d[k].to_numpy()[ok]
    return a

def trailing(cs, t, w):
    return cs[t] - cs[t - w]

def features(a, at=None):
    """a: arrays h, l, c, qv, n indexed by minute (NaN = no bar). One row per usable hour, or per minute in `at`."""
    n = len(a["c"]); have = np.isfinite(a["c"]); live = np.flatnonzero(have & (np.nan_to_num(a["qv"]) > 0))
    if len(live) < 2 * WEEK:
        return None
    first, last = live[0], live[-1]
    c = pd.Series(np.log(a["c"])).ffill().to_numpy(copy=True); c[:first] = c[first]
    p = np.r_[c[0], c]                                        # p[t]: last price before minute t
    hi = np.where(have, np.log(np.where(have, a["h"], 1)), c); lo = np.where(have, np.log(np.where(have, a["l"], 1)), c)
    r5 = np.zeros(n + 1); r5[5:] = p[5:] - p[:-5]; s = r5 ** 2 / 5                 # each minute is covered by five overlapping returns
    S = np.cumsum(s); N = np.cumsum(s * (r5 < 0))
    V = np.r_[0, np.cumsum(np.nan_to_num(a["qv"]))]; K = np.r_[0, np.cumsum(np.nan_to_num(a["n"]))]
    miss = ~(have & (np.nan_to_num(a["qv"]) > 0))    # a halt keeps printing bars with zero volume
    miss[last + 1:] = False; M = np.r_[0, np.cumsum(miss)]
    if at is None:
        t = np.arange(0, n + 1, 60); t = t[(t >= first + WEEK) & (t <= last) & (t >= WEEK + 1440)]
        t = t[(trailing(M, t, 1440) <= 72) & (trailing(M, t, WEEK) <= 504)]    # at most 5% missing, looking back only
    else:
        t = np.asarray(at)
    rv = lambda w: np.maximum(trailing(S, t, w - 4) * w / (w - 4), FLOOR)   # overlapping five-minute returns
    q = {k: rv(w) for k, w in (("rv15", 15), ("rv1h", 60), ("rv4h", 240), ("rv1d", 1440), ("rv1w", WEEK))}
    f = {k: np.log(v) for k, v in q.items()}
    roll = lambda x, w: pd.Series(x).rolling(w, min_periods=1).max().to_numpy()
    for k, w in (("1h", 60), ("1d", 1440)):
        tot = np.maximum(trailing(S, t, w - 4), 1e-12)
        f["neg" + k] = np.clip(trailing(N, t, w - 4) / tot, 0, 1)
        f["jump" + k] = np.minimum(roll(s, w - 4)[t] / tot, 1)
    for k, w in (("1d", 1440), ("1w", WEEK)):
        f["lev" + k] = np.minimum(p[t] - p[t - w], 0) / np.sqrt(q["rv" + k])
    for k, C in (("volume", V), ("count", K)):
        f[k] = np.log1p(trailing(C, t, 60)) - np.log1p(trailing(C, t, WEEK) / 168)
    for k, w in (("1h", 60), ("4h", 240), ("1d", 1440)):
        g = roll(hi, w)[t - 1] + roll(-lo, w)[t - 1]
        f["range" + k] = np.log(np.maximum(g, 1e-4)) - f["rv" + k] / 2
    f["z"] = (p[t] - p[t - 60]) / np.sqrt(q["rv1h"]); f["q"] = f["z"] ** 2
    out = {k: v for k, v in f.items()}
    out["hour"] = t // 60
    for h in HORIZONS:
        e = np.minimum(t + h, n); ok = t + h <= n
        x = np.maximum((S[e] - S[np.minimum(t + 4, n)]) * h / (h - 4), FLOOR)
        out[f"y{h}"] = np.where(ok, x, np.nan)
        out[f"r{h}"] = np.where(ok, p[e] - p[t], np.nan)
        out[f"s{h}"] = np.where(ok, p[e] - p[np.minimum(t + 1, n)], np.nan)
    out["miss1h"] = trailing(M, t, 60)          # used only in the halt check, never as an input
    out["ends"] = (last < t + 60 - 1) & (last < n - 1440)
    return pd.DataFrame(out)
