"""Cross-section average within each hour, daily means, circular seven-day block bootstrap."""
import numpy as np, pandas as pd

def daily(base, x):
    """x: DataFrame aligned with base. Average assets within the hour, then hours within the day."""
    h = x.groupby([base.day.to_numpy(), base.hour.to_numpy()]).mean()
    return h.groupby(level=0).mean()

def draws(n, length=None, block=7, B=5000, seed=1):
    length = length or n; rng = np.random.default_rng(seed); k = int(np.ceil(length / block))
    i = (rng.integers(0, n, (B, k))[:, :, None] + np.arange(block)) % n
    return i.reshape(B, -1)[:, :length]

def interval(x, level=.975, **kw):
    x = np.asarray(x, float); m = x[draws(len(x), **kw)].mean(1); q = (1 - level) / 2
    return x.mean(), *np.quantile(m, [q, 1 - q]), m.std()
