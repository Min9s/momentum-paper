"""Added after the confirmatory results were seen: the same decisions without 10 and 11 October 2025."""
import json, pickle, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import pandas as pd, decide
CFG = json.loads((R / "config/confirm.json").read_text()); b, S, _ = pickle.load(open(R / "data/confirmation/scores_60.pkl", "rb"))
day = (pd.Timestamp("2020-12-01") + pd.to_timedelta(b.day, unit="D")).dt.strftime("%Y-%m-%d"); crash = day.isin(["2025-10-10", "2025-10-11"])
q = day.str[:4] + "Q" + ((day.str[5:7].astype(int) + 2) // 3).astype(str)
def part(k):
    return b[k].reset_index(drop=True), {s: v[k.to_numpy()].reset_index(drop=True) for s, v in S.items()}
r = decide.evaluate(decide.series(*part(~crash)), CFG["flip_threshold"]); r["rows_removed"] = int(crash.sum())
k = (q == "2025Q4") & ~crash
r["quarter_2025Q4"] = {s: 1e3 * float(S[s]["size"][k].mean()) for s in ("time", "range")}
(R / "results/confirmation/without_crash.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
