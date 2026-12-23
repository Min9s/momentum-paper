"""Nested volatility and return forecasts, monthly expanding estimation, and score shares."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from panel import HAR, MORE, RANGE, MARKET, FLOOR, START

STAGES = ["last", "har", "time", "strong", "range", "tree"]
LABEL = {"last": "Last hour", "har": "HAR", "time": "HAR, hour of week", "strong": "Strong, no range",
         "range": "Strong, with range", "tree": "Boosted trees"}
NUM = HAR + MORE + MARKET + RANGE + ["q", "z"]
PICK = {"har": HAR, "time": HAR, "strong": HAR + MORE + MARKET, "range": HAR + MORE + MARKET + RANGE}

def assemble(frames, member):
    """frames: {asset: features}; member: bool DataFrame month x asset (index = month number from 2020-12)."""
    names = [a for a in member if a in frames and member[a].any()]
    d = pd.concat([frames[a].assign(a=i) for i, a in enumerate(names)], ignore_index=True)
    when = START + pd.to_timedelta(d.hour, unit="h")
    d["m"] = (when.dt.year - START.year) * 12 + when.dt.month - START.month
    d["how"] = when.dt.day_of_week * 24 + when.dt.hour
    d["day"] = d.hour // 24
    mem = member[names].to_numpy(); top = mem.shape[0]
    d["in"] = mem[np.minimum(d.m, top - 1), d.a] & (d.m < top)
    enter = np.array([np.flatnonzero(mem[:, i])[0] for i in range(len(names))]); d["enter"] = enter[d.a]
    g = d[d["in"]].groupby("hour")[["rv1h", "rv1d"]].mean()
    btc = frames["BTCUSDT"].set_index("hour").rv1h if "BTCUSDT" in frames else g.rv1h
    d["mkt1h"], d["mkt1d"], d["btc1h"] = d.hour.map(g.rv1h), d.hour.map(g.rv1d), d.hour.map(btc)
    d = d[d.m >= 1].dropna(subset=NUM).reset_index(drop=True)
    return d, names

def run(d, n_assets, h=60, stages=STAGES, first_test=13, tree_every=3):
    """One-step scores for members in every test month. Month m trains only on targets complete by its start."""
    d = d[np.isfinite(d[f"y{h}"])].reset_index(drop=True)
    y, r, rs = np.log(d[f"y{h}"].to_numpy()), d[f"r{h}"].to_numpy(), d[f"s{h}"].to_numpy()
    X = d[NUM].to_numpy(); ref = X.mean(0) * 0
    end = START + pd.to_timedelta(d.hour * 60 + h - 1, unit="min")
    avail = ((end.dt.year - START.year) * 12 + end.dt.month - START.month).to_numpy() + 1
    use = np.maximum(avail, d.enter.to_numpy()); m = d.m.to_numpy()
    a, how, z = d.a.to_numpy(), d.how.to_numpy(), d.z.to_numpy()
    na, nh = n_assets, 168; P = na + nh + len(NUM)
    col = {k: na + nh + i for i, k in enumerate(NUM)}
    G, g = np.zeros((P, P)), np.zeros(P)
    o = d.rv1h.to_numpy(); T = np.c_[np.ones(len(d)), X[:, -2:]]; A0, b0 = np.zeros((3, 3)), np.zeros(3)
    test = d["in"].to_numpy(); out = {}; coef = []; trees = {}
    F = np.c_[X[:, :-2], a * 0 + how % 24, how // 24]
    wk = NUM.index("rv1w")
    for k in ("rv1h", "rv1d", "rv15", "rv4h"):
        F[:, NUM.index(k)] -= X[:, wk]
    FT = np.c_[F, X[:, -2:]]
    for mm in range(1, int(m.max()) + 1):
        new = np.flatnonzero(use == mm)
        for i in np.array_split(new, max(1, len(new) // 100000)):
            D = np.zeros((len(i), P)); D[np.arange(len(i)), a[i]] = 1; D[np.arange(len(i)), na + how[i]] = 1
            D[:, na + nh:] = X[i]; G += D.T @ D; g += D.T @ y[i]
        A0 += T[new].T @ T[new]; b0 += T[new].T @ (y[new] - o[new])
        te = np.flatnonzero((m == mm) & test)
        if mm < first_test or not len(te):
            continue
        tr = np.flatnonzero(use <= mm)
        for s in stages:
            logv = []
            for trend in (False, True):
                if s == "last":
                    k = [0, 1, 2] if trend else [0]
                    b = np.linalg.solve(A0[np.ix_(k, k)], b0[k]); f = lambda i: o[i] + T[np.ix_(i, k)] @ b
                elif s == "tree":
                    Z = FT if trend else F
                    if (mm - first_test) % tree_every == 0:
                        trees[trend] = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                            min_samples_leaf=1000, early_stopping=False, random_state=0).fit(Z[tr], y[tr] - X[tr, wk])
                    f = lambda i: X[i, wk] + trees[trend].predict(Z[i])
                else:
                    k = list(range(na)) + (list(range(na, na + nh)) if s != "har" else [])
                    x = [NUM.index(v) for v in PICK[s] + (["q", "z"] if trend else [])]
                    k += [na + nh + j for j in x]
                    b = np.linalg.lstsq(G[np.ix_(k, k)], g[k], rcond=1e-12)[0]
                    ba, bh, bx = b[:na], (b[na:na + nh] if s != "har" else np.zeros(nh)), b[-len(x):]
                    f = lambda i: ba[a[i]] + bh[how[i]] + X[np.ix_(i, x)] @ bx
                ft = f(tr); c = np.log(np.mean(np.exp(y[tr] - ft)))
                logv.append(f(te) + c)
                if trend:
                    u = r[tr] * np.exp(-(ft + c) / 2); bz = (z[tr] @ u) / (z[tr] @ z[tr])
                    if s not in ("last", "tree"):
                        coef.append((mm, s, bx[-2], bx[-1], bz))
            v0, v1 = np.exp(logv[0]), np.exp(logv[1]); Y = np.exp(y[te]); mu = bz * z[te]
            e = r[te] / np.sqrt(v1); es = rs[te] / np.sqrt(v1)
            q0 = Y / v0
            out.setdefault(s, []).append(pd.DataFrame({
                "i": te, "size": .5 * (np.log(v0 / v1) + Y * (1 / v0 - 1 / v1)),
                "size_r2": .5 * (np.log(v0 / v1) + r[te] ** 2 * (1 / v0 - 1 / v1)),
                "direction": e * mu - mu ** 2 / 2, "flip": e * mu, "flip_skip": es * mu,
                "loss": q0 - np.log(q0) - 1,
                "log_mse": (y[te] - logv[0]) ** 2, "log_mse_gain": (y[te] - logv[0]) ** 2 - (y[te] - logv[1]) ** 2, "mu_bp": 1e4 * mu * np.sqrt(v1)}))
    res = {s: pd.concat(v) for s, v in out.items()}
    base = d.loc[next(iter(res.values())).i, ["a", "hour", "day", "m", "z", "ends", "miss1h", f"y{h}"]].reset_index(drop=True)
    return base, {s: v.drop(columns="i").reset_index(drop=True) for s, v in res.items()}, \
        pd.DataFrame(coef, columns=["m", "stage", "b_q", "b_z", "b_mean"])
