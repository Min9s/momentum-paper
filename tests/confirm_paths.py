"""Parts of the final run that a 2024 rehearsal does not reach: exposed days and microsecond timestamps."""
import json, pickle, sys, tempfile, zipfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import numpy as np, pandas as pd, archive, confirm, panel
with tempfile.TemporaryDirectory() as t:
    t = Path(t); b, S, _ = pickle.load(open(R / "data/rehearsal/scores_60.pkl", "rb"))
    confirm.CFG["exposed_days"] = ["2024-06-07", "2024-01-03"]; r = confirm.score(b, S, t)
    assert r["without_exposed_days"]["days"] == r["primary"]["days"] - 2 and r["conclusion_from"] in ("primary", "without_exposed_days")
    assert {f.name for f in t.iterdir()} >= {"hypotheses.json", "table3.csv", "by_quarter.csv", "by_contract.csv"}
    a0 = int(pd.Timestamp("2024-01-01").timestamp() * 1000); d = {}
    for name, k in (("ms", 1), ("us", 1000)):
        (t / name).mkdir(); rows = "\n".join(",".join(map(str, [(a0 + i * 60000) * k, 1, 2, .5, 1 + i, 1, 0, 10, 3, 0, 0, 0])) for i in range(50))
        with zipfile.ZipFile(t / name / "X-1m-2024-01.zip", "w") as z: z.writestr("X-1m-2024-01.csv", rows)
        d[name] = panel.read_minutes(t / name)["c"]
    assert np.isfinite(d["ms"]).sum() == 50 and np.array_equal(d["ms"], d["us"], equal_nan=True)
try: archive.fetch(("BTCUSDT", "1m", "2025-01")); raise SystemExit("later month was not refused")
except ValueError: pass
print("ok")
