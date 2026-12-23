"""Monthly choice of contracts from daily bars, using only the previous 90 days."""
import json, zipfile
from pathlib import Path
import pandas as pd
COL = ["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "x"]
CONFIG = Path(__file__).resolve().parents[1] / "config"

def excluded():
    return set(json.loads((CONFIG / "excluded.json").read_text()))

def daily_volume(folder, last_day):
    """Dollar volume, day x contract. *SETTLED files repeat the base file except for 17 BNX and MINA days, so they are skipped."""
    frames = []
    for s in sorted(p.name for p in folder.iterdir() if "SETTLED" not in p.name):
        for f in sorted((folder / s).glob("*.zip")):
            if f.stem[-7:] > last_day[:7]:
                continue
            d = pd.read_csv(zipfile.ZipFile(f).open(f.name[:-4] + ".csv"), header=None, names=COL, dtype=str)
            d = d[d.t != "open_time"]; t = d.t.astype("int64"); t = t.where(t < 10**14, t // 1000)
            frames.append(pd.DataFrame({"s": s, "day": pd.to_datetime(t, unit="ms"), "qv": d.qv.astype(float)}))
    q = pd.concat(frames).pivot_table(index="day", columns="s", values="qv").asfreq("D")
    assert q.index[-1] <= pd.Timestamp(last_day)
    return q

def choose(qv, first_month, last_month, n=30):
    traded = qv > 0; first, no = traded.idxmax(), excluded(); rows = []
    for m in pd.date_range(first_month, last_month, freq="MS"):
        w = qv.loc[m - pd.Timedelta(days=90): m - pd.Timedelta(days=1)]
        ok = [s for s in qv if s not in no and first[s] <= m - pd.Timedelta(days=90) and w[s].iloc[-1] > 0]
        med = w[ok].fillna(0).median().sort_values(ascending=False)
        rows += [(m.strftime("%Y-%m"), k + 1, s, v) for k, (s, v) in enumerate(med.head(n).items())]
    return pd.DataFrame(rows, columns=["month", "rank", "symbol", "median_usd"]), traded[::-1].idxmax()
