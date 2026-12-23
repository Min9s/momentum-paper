"""Table 3, strength, year, asset, and power results from the saved scores."""
import sys, pickle, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, model, inference as inf
from scipy.stats import norm
R = Path(__file__).resolve().parents[1]; which = sys.argv[1]
b, S, coef = pickle.load(open(R / f"data/est_{which}_60.pkl", "rb"))
O = R / f"results/{which}"; O.mkdir(exist_ok=True); pd.set_option("display.width", 220, "display.max_columns", 40)
sigma = np.sqrt(b.y60).median(); dD = .5 * (2e-4 / sigma) ** 2; K = 1e3
print(f"{which}: {len(b)} asset-hours, {b.day.nunique()} days, {b.asset.nunique()} assets; median hourly vol {1e4*sigma:.1f} bp; delta_D {K*dD:.4f}e-3, flip threshold {2*K*dD:.4f}e-3")
(O / "thresholds.json").write_text(json.dumps({"sigma_bp": 1e4 * sigma, "dD": K * dD, "flip": 2 * K * dD}))
rows = []
for s, v in S.items():
    x = inf.daily(b, v); L = x["loss"].mean(); dS = .005 * L
    r = {"stage": s, "loss": L, "dS": K * dS, "size_pct": 200 * x["size"].mean() / L}
    x["gap"] = x["size"] - x.direction; x["gap_half"] = x["size"] - x.flip / 2
    for c in ("size", "size_r2", "direction", "flip", "flip_skip", "gap", "gap_half"):
        e, lo, hi, se = inf.interval(x[c]); r |= {c: K * e, c + "_L": K * lo, c + "_U": K * hi, c + "_se": K * se}
    i = inf.draws(len(x)); q = 200 * x["size"].to_numpy()[i].mean(1) / x["loss"].to_numpy()[i].mean(1)
    r["pct_L"], r["pct_U"] = np.quantile(q, [.0125, .9875])
    r["assets_pos"] = (v["size"].groupby(b.asset).mean() > 0).mean()
    r["mean_abs_mu_bp"] = v.mu_bp.abs().mean(); rows.append(r)
    r["_"] = 0
T = pd.DataFrame(rows).drop(columns="_"); T.to_csv(O / "table3.csv", index=False)
print(T[["stage", "loss", "size_pct", "pct_L", "pct_U", "size", "size_L", "size_U", "size_r2", "size_r2_se", "assets_pos"]].round(4).to_string())
print(T[["stage", "direction", "direction_L", "direction_U", "flip", "flip_L", "flip_U", "flip_skip", "flip_skip_L", "flip_skip_U", "gap_L", "gap_half_L", "mean_abs_mu_bp"]].round(4).to_string())
for a, c in (("har", "time"), ("time", "strong"), ("strong", "range"), ("range", "tree")):
    if a in S and c in S:
        q = lambda s: S[s]["loss"]      # both losses share the realised variance, so the difference is a QLIKE gain
        z = inf.daily(b, pd.DataFrame({"x": q(a) - q(c)})).x; print(f"  loss gain {a}->{c}: {100*z.mean()/T.set_index('stage').loss[a]:.2f}%")
print("last coefficients\n", coef[coef.m == coef.m.max()].round(5).to_string(index=False))
cut = [0, .5, 1, 1.5, 2, np.inf]; yr = 2020 + (b.m + 11) // 12
qtr = (b.m - 1) // 3; out = {}
for s in ("strong", "range"):
    v = S[s]; g = pd.cut(b.z.abs(), cut, right=False); tot = v["size"].sum()
    print(f"== {s}: by trend strength"); rec = []
    for side, mask in (("all", b.z == b.z), ("up", b.z > 0), ("down", b.z < 0)):
        for lev in g.cat.categories:
            k = (g == lev) & mask; x = inf.daily(b[k], v[k]); e, lo, hi, se = inf.interval(x["size"]); f, fl, fh, _ = inf.interval(x.flip)
            rec.append((side, str(lev), k.mean(), K * e, K * lo, K * hi, 200 * e / x["loss"].mean(), v["size"][k].sum() / tot, K * f, K * fl, K * fh))
    st = pd.DataFrame(rec, columns="side strength share size L U pct contribution flip fL fU".split()); st.to_csv(O / f"strength_{s}.csv", index=False); print(st.round(3).to_string())
    for name, key in (("year", yr), ("quarter", qtr)):
        rec = []
        for y in sorted(key.unique()):
            k = key == y; x = inf.daily(b[k], v[k]); e, lo, hi, _ = inf.interval(x["size"]); f, fl, fh, _ = inf.interval(x.flip)
            rec.append((y, K * e, K * lo, K * hi, 200 * e / x["loss"].mean(), K * x.direction.mean(), K * f, K * fl, K * fh))
        t = pd.DataFrame(rec, columns=[name] + "size L U pct direction flip fL fU".split()); t.to_csv(O / f"{name}_{s}.csv", index=False)
        print(t.round(3).to_string() if name == "year" else f"  quarters positive: {(t['size']>0).sum()}/{len(t)}")
    rec = []
    for a, k in b.groupby("asset").groups.items():
        x = inf.daily(b.loc[k], v.loc[k]); e, lo, hi, _ = inf.interval(x["size"], B=2000); f, fl, fh, _ = inf.interval(x.flip, B=2000)
        rec.append((a, len(k), K * e, K * lo, K * hi, 200 * e / x["loss"].mean(), K * x.direction.mean(), K * f, K * fl, K * fh))
    t = pd.DataFrame(rec, columns="asset n size L U pct direction flip fL fU".split()).sort_values("n", ascending=False); t.to_csv(O / f"asset_{s}.csv", index=False)
    ten = t.asset.isin([a + "USDT" for a in "BTC ETH SOL BNB XRP ADA DOGE LINK LTC AVAX".split()])
    print(t.head(30).round(3).to_string()); print("  positive:", (t["size"] > 0).mean().round(3), "size L>0:", (t.L > 0).sum(), "U<0:", (t.U < 0).sum(), "flip L>0:", (t.fL > 0).sum(), "U<0:", (t.fU < 0).sum())
    for nm, k in (("ten", b.asset.isin(t.asset[ten])), ("others", ~b.asset.isin(t.asset[ten]))):
        if k.sum():
            x = inf.daily(b[k], v[k]); e, lo, hi, _ = inf.interval(x["size"]); f, fl, fh, _ = inf.interval(x.flip); print(f"  {nm}: size {K*e:.3f} [{K*lo:.3f},{K*hi:.3f}] {200*e/x['loss'].mean():.2f}%  flip {K*f:.3f} [{K*fl:.3f},{K*fh:.3f}]")
    # power for a 638-day later sample
    x = inf.daily(b, v); L = x["loss"].mean(); ii = inf.draws(len(x), length=638, B=5000, seed=2); zc = norm.ppf(.9875); P = {}
    for c, eff in (("size", {"zero": 0, "half dS": .0025 * L, "dS": .005 * L, "estimate": x["size"].mean()}), ("flip", {"zero": 0, "2dD": 2 * dD, "4dD": 4 * dD, "estimate": x.flip.mean()})):
        u = x[c].to_numpy() - x[c].mean(); m = u[ii].mean(1); w = u[ii]; k = 638 // 7
        se = w[:, :k * 7].reshape(len(w), k, 7).mean(2).std(1, ddof=1) / np.sqrt(k)
        thr = .005 * L if c == "size" else 2 * dD
        for n, e in eff.items():
            P[f"{c}: {n}"] = dict(effect=K * e, se=K * se.mean(), L_above_0=((m + e - zc * se) > 0).mean(), U_below_threshold=((m + e + zc * se) < thr).mean(),
                                 no_meaningful=(((m + e - zc * se) <= 0) & ((m + e + zc * se) < thr)).mean())
    P = pd.DataFrame(P).T; P.to_csv(O / f"power_{s}.csv"); print("== power, 638 days\n", P.round(3).to_string())
