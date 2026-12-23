"""Changing every bar after hour T must leave every input at or before T unchanged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, panel
g = np.random.default_rng(0); n = 40 * 1440; T = 30 * 1440
c = 100 * np.exp(np.cumsum(g.normal(0, 5e-4, n))); a = dict(c=c, h=c * 1.0003, l=c * .9997, qv=g.exponential(1e4, n), n=g.poisson(50, n) * 1.)
b = {k: v.copy() for k, v in a.items()}
for k in ("c", "h", "l"): b[k][T:] *= np.exp(np.cumsum(g.normal(0, 5e-3, n - T)))
b["qv"][T:] *= 9
fa, fb = panel.features(a), panel.features(b); same = fa.hour * 60 <= T
inp = [k for k in fa if k[0] not in "yrs" or k.startswith("rv") or k.startswith("range")]
inp = [k for k in inp if k != "ends"]
assert same.sum() > 400 and np.allclose(fa.loc[same, inp], fb.loc[same, inp], atol=1e-10)
assert not np.allclose(fa.loc[same, "r60"].iloc[-1], fb.loc[same, "r60"].iloc[-1])
t = int(fa.hour.iloc[300]) * 60; p = lambda i: np.log(c[i - 1])
assert np.isclose(fa.r60.iloc[300], p(t + 60) - p(t)); assert np.isclose(fa.rv1h.iloc[300], np.log(sum((p(j) - p(j - 5)) ** 2 for j in range(t - 55, t + 1)) * 12 / 56))
assert np.isclose(fa.y60.iloc[300], sum((p(j) - p(j - 5)) ** 2 for j in range(t + 5, t + 61)) * 12 / 56)
print("ok", inp)
# The choice of hours must not depend on later gaps either: a halt later on day 30 leaves earlier hours in place.
d = {k: v.copy() for k, v in a.items()}; H = 30 * 1440 + 600; d["qv"][H:H + 600] = 0
fd = panel.features(d); old = set(fa.hour[fa.hour * 60 <= H]); assert old == set(fd.hour[fd.hour * 60 <= H])
assert not set(range((H + 120) // 60, (H + 1440) // 60)) & set(fd.hour)
print("ok, hour selection looks back only")
