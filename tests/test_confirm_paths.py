"""Parts of the confirmatory run on made-up scores: days left out, microsecond timestamps, and the sealed period."""
import sys, tempfile, zipfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import numpy as np, pandas as pd, archive, confirm, panel
with tempfile.TemporaryDirectory() as t:
    t = Path(t); g = np.random.default_rng(0); hours = np.repeat(np.arange(37 * 730, 37 * 730 + 24 * 60), 5); n = len(hours); day = hours // 24
    b = pd.DataFrame({"hour": hours, "day": day, "a": np.tile(np.arange(5), n // 5), "z": g.normal(size=n), "miss1h": 0., "ends": False}); b["asset"] = [f"C{i}" for i in b.a]
    col = ["size", "size_r2", "direction", "flip", "flip_skip", "log_mse", "log_mse_gain"]
    S = {s: pd.DataFrame(g.normal(size=(n, 7)) * .01 + .001, columns=col).assign(loss=g.exponential(.4, n)) for s in confirm.model.STAGES}
    confirm.CFG["exposed_days"] = [str((pd.Timestamp("2020-12-01") + pd.Timedelta(days=int(k))).date()) for k in (day[0] + 3, day[0] + 20)]; r = confirm.score(b, S, t)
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
print("ok, confirmatory run handles its special cases")
