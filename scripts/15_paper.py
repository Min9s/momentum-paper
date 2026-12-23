"""Figures, tables and every number quoted in the paper, read from saved results. Writes paper/numbers.tex,
paper/tab_*.tex and paper/figures/*.pdf."""
import json, pickle, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("pdf"); import matplotlib.pyplot as plt
import decide, inference as inf, model, universe
P = R / "paper"; K = 1e3; LV = decide.LEVEL; N = {}
SIZE, PALE, DIR, INK, GREY = "#1F5A9E", "#8DB0D8", "#C8641B", "#222222", "#8A8A8A"
J = lambda p: json.loads((R / "results" / p).read_text())
CFG = json.loads((R / "config/confirm.json").read_text())
H = {"old": J("all30/hypotheses.json"), "new": J("confirmation/hypotheses.json"), "nc": J("confirmation/without_crash.json")}
CHK = H["new"]; H["new"] = CHK["primary"]
load = lambda p: pickle.load(open(R / p, "rb"))
FULL = {"old": load("data/est_all30_60.pkl"), "new": load("data/confirmation/scores_60.pkl")}
neg = lambda s: re.sub(r"-(?=0\.0+\b)", "", s).replace("-", "$-$")
f = lambda v, d=2: neg(f"{v:.{d}f}")
iv = lambda lo, hi, d=2: neg(f"[{lo:.{d}f}, {hi:.{d}f}]")
def put(k, v): N[k] = v if isinstance(v, str) else f"{v:,}"

# numbers for the text ----------------------------------------------------------------------------------------------
for p, r in H.items():
    for k, c, d in (("a", "size_time", 2), ("b", "drop_time", 2), ("c", "flip", 3), ("har", "size_har", 2), ("rest", "size_range", 2), ("bh", "drop_har", 2), ("cskip", "flip_skip", 3)):
        put(f"{p}.{k}", f(r[c]["estimate_e3"], d)); put(f"{p}.{k}.i", iv(*r[c]["interval_e3"], d))
    for k, c in (("pa", "size_pct_time"), ("ph", "size_pct_har"), ("pr", "size_pct_range")):
        put(f"{p}.{k}", f(r[c]["estimate"])); put(f"{p}.{k}.i", iv(*r[c]["interval"]))
    for k, c in (("s", "absorbed_from_time"), ("sh", "absorbed_from_har")):
        put(f"{p}.{k}", f(100 * r[c]["estimate"], 0)); put(f"{p}.{k}.i", iv(*(100 * np.array(r[c]["interval"])), 0))
    put(f"{p}.c.ratio", f(100 * abs(r["flip"]["estimate_e3"]) / r["flip_threshold_e3"], 0))
    put(f"{p}.c.upratio", f(100 * r["flip"]["interval_e3"][1] / r["flip_threshold_e3"], 0))
assert all(H[p][k] for p in H for k in "abc") and all(CHK[k][h] for k in CHK if isinstance(CHK[k], dict) and "a" in CHK[k] for h in "abc")
put("thr", f"{H['new']['flip_threshold_e3']:.3f}"); put("vol", f"{CFG['median_hourly_vol_bp']:.1f}")
S_ = {"old": J("all30/slope.json")["all_days"], "new": J("confirmation/slope.json")["all_days"]}
for p, s in S_.items():
    for k, c in (("t", "bp_at_typical_trend"), ("two", "bp_at_z_2")):
        put(f"{p}.bp.{k}", f(s[c][0])); put(f"{p}.bp.{k}.i", iv(*s[c][1:]))
n_new, n_nc = H["new"]["days"], H["nc"]["days"]
for k, c in (("a", "size_time"), ("rest", "size_range")):
    put(f"crash.{k}", f(100 * (1 - H["nc"][c]["estimate_e3"] * n_nc / (H["new"][c]["estimate_e3"] * n_new)), 0))
put("crash.rows", H["nc"]["rows_removed"]); put("big.s", f(100 * CHK["without_largest_hour"]["absorbed_from_time"]["estimate"], 0))
put("big.a", f(CHK["without_largest_hour"]["size_time"]["estimate_e3"]))
Y = J("all30/hypotheses_by_year.json")
for y, r in Y.items():
    for k, c in (("a", "size_time"), ("b", "drop_time")): put(f"y{y}.{k}", f(r[c][0])); put(f"y{y}.{k}.i", iv(*r[c][1:]))
pw = pd.read_csv(R / "results/all30/power_hypotheses.csv"); pw = pw[pw["interval level"] > .96]
put("pow.full", f(100 * pw.iloc[0]["all three"], 0)); put("pow.half", f(100 * pw.iloc[2]["all three"], 0))
b, S, _ = FULL["new"]; when = pd.Timestamp("2020-12-01") + pd.to_timedelta(b.hour, unit="h"); two = when.dt.strftime("%Y-%m-%d").isin(["2025-10-10", "2025-10-11"]); v = S["time"]["size"]
put("crash.hour", f(100 * v[when == pd.Timestamp("2025-10-10 21:00")].sum() / v[two].sum(), 0)); big = (b.z.abs() >= 1.5) & ~two
put("calm.strong", f(100 * v[big].sum() / v[~two].sum(), 0))
q = pd.read_csv(R / "data/raw/1d/BTCUSDT/BTCUSDT-1d-2025-10.zip"); q = q[pd.to_datetime(q.open_time, unit="ms") == "2025-10-10"].iloc[0]
put("btc.close", f(100 * (1 - q.close / q.open), 0)); put("btc.low", f(100 * (1 - q.low / q.open), 0))
b, S, _ = FULL["old"]; v = S["range"]["size"]; i = v.idxmax(); assert b.asset[i] == "FILUSDT"; put("fil", f(100 * v[i] / v.sum(), 0))
g = pd.read_csv(R / "results/confirmation/by_group.csv").set_index("g")
for k, n in (("earlier ten", "ten"), ("others", "oth")): put(f"g.{n}.a", f(g.time[k])); put(f"g.{n}.r", f(g.range[k]))
c = pd.read_csv(R / "results/confirmation/by_contract.csv"); put("bc.a", int((c.time > 0).sum())); put("bc.b", int((c["drop"] > 0).sum())); put("bc.r", int((c.range > 0).sum())); put("bc.n", len(c))
q = pd.read_csv(R / "results/confirmation/by_quarter.csv").set_index("g").time; put("q.max", f(q["2025Q4"], 1)); q = q.drop("2025Q4"); put("q.lo", f(q.min())); put("q.hi", f(q.max()))

# baseline by baseline ----------------------------------------------------------------------------------------------
rec = []
for p, (b, S, _) in FULL.items():
    for s in model.STAGES:
        x = inf.daily(b, S[s]); i = inf.draws(len(x)); m = {c: x[c].to_numpy()[i].mean(1) for c in ("size", "loss", "flip", "size_r2")}
        r = {"p": p, "s": s, "loss": x.loss.mean(), "size": K * x["size"].mean(), "pct": 200 * x["size"].mean() / x.loss.mean(), "flip": K * x.flip.mean(), "r2": K * x.size_r2.mean()}
        for c, v in (("size", K * m["size"]), ("pct", 200 * m["size"] / m["loss"]), ("flip", K * m["flip"]), ("r2", K * m["size_r2"])):
            r[c + "L"], r[c + "U"] = decide.band(v, LV)
        rec.append(r)
        put(f"{p}.{s}.pct", f(r["pct"])); put(f"{p}.{s}.pct.i", iv(r["pctL"], r["pctU"])); put(f"{p}.{s}.r2", f(r["r2"])); put(f"{p}.{s}.r2.i", iv(r["r2L"], r["r2U"])); put(f"{p}.{s}.loss", f(r["loss"], 3))
T = pd.DataFrame(rec).set_index(["p", "s"])
for p in ("old", "new"):
    assert np.isclose(T.loc[(p, "time"), "size"], H[p]["size_time"]["estimate_e3"]) and np.isclose(T.loc[(p, "range"), "pctU"], H[p]["size_pct_range"]["interval"][1])
LAB = {"last": "Last hour", "har": "HAR", "time": "HAR, hour of week", "strong": "Strong, no range", "range": "Strong, with range", "tree": "Boosted trees"}
out = []
for s in model.STAGES:
    a, b_ = T.loc[("old", s)], T.loc[("new", s)]
    out.append(" & ".join([LAB[s]] + [v for r in (a, b_) for v in (f(r.loss, 3), f(r.pct), f(r.flip, 3))]) + r"\\")
    out.append(" & ".join([""] + [v for r in (a, b_) for v in ("", iv(r.pctL, r.pctU), iv(r.flipL, r.flipU, 3))]) + r"\\" + ("[3pt]" if s != "tree" else ""))
(P / "tab_baselines.tex").write_text("\n".join(out))

# hypotheses --------------------------------------------------------------------------------------------------------
def row(name, crit, get, d, unit=1):
    e = [get(H[p]) for p in ("old", "new", "nc")]
    return [" & ".join([name, crit] + [f(unit * v[0], d) for v in e]) + r"\\", " & ".join(["", ""] + [iv(unit * v[1], unit * v[2], d) for v in e]) + r"\\[3pt]"]
g = lambda c: (lambda r: (r[c]["estimate_e3"], *r[c]["interval_e3"])); h = lambda c: (lambda r: (r[c]["estimate"], *r[c]["interval"]))
rows = [r"\multicolumn{5}{@{}l}{\textit{Panel A. Tested predictions} (log-score units $\times 10^{3}$)}\\[2pt]"]
rows += row("Size gain, HAR with hour of week", "lower end $>0$", g("size_time"), 2) + row("Reduction under the strong baseline", "lower end $>0$", g("drop_time"), 2) + row("Sign-flipping part", r"upper end $<\n{thr}$", g("flip"), 3)
rows += [r"Criteria met & & all three & all three & all three\\", r"\midrule", r"\multicolumn{5}{@{}l}{\textit{Panel B. Reported alongside} (\%)}\\[2pt]"]
rows += row("Share of the gain absorbed", "", h("absorbed_from_time"), 0, 100) + row("Share absorbed, starting from HAR", "", h("absorbed_from_har"), 0, 100)
rows += row("Remaining size gain, \\% of loss", "compared with 1", h("size_pct_range"), 2)
(P / "tab_hypotheses.tex").write_text("\n".join(rows))

# data --------------------------------------------------------------------------------------------------------------
sets, D = {}, {}
last = {}
qv = universe.daily_volume(R / "data/raw/1d", "2026-09-30")
for p, (b, S, _) in FULL.items():
    sets[p] = set(b.asset); az = b.z.abs(); x = inf.daily(b, S["time"])
    end = {s: (qv[s] > 0)[lambda v: v].index.max() for s in sets[p]}
    D[p] = [f"{b.day.nunique():,}", f"{b.asset.nunique()}", f"{sum(pd.Timestamp(v) < pd.Timestamp('2026-09-29') for v in end.values())}", f"{len(b):,}", f"{b.hour.nunique():,}", f"{1e4 * np.sqrt(b.y60).median():.1f}",
            f"{az.median():.2f}", f"{100 * (az >= 1.5).mean():.1f}"]
    put(f"{p}.n", len(b)); put(f"{p}.days", int(b.day.nunique())); put(f"{p}.contracts", int(b.asset.nunique())); put(f"{p}.stopped", D[p][2]); put(f"{p}.vol", D[p][5]); put(f"{p}.strongshare", D[p][7])
put("new.unseen", len(sets["new"] - sets["old"])); put("both", len(sets["old"] | sets["new"]))
names = ["Days", "Contracts", r"\quad of which no longer traded by 30 September 2026", "Contract-hours", "Forecast hours", "Median one-hour realised volatility (bp)", r"Median absolute trend, $|z|$", r"Share of contract-hours with $|z|\geq 1.5$ (\%)"]
(P / "tab_data.tex").write_text("\n".join(f"{n} & {a} & {c}" + r"\\" for n, a, c in zip(names, D["old"], D["new"])))

# appendix ----------------------------------------------------------------------------------------------------------
rec = []; X = pd.read_csv(R / "results/confirmation/exploratory_horizons.csv")
for hz in (15, 30, 60, 120, 240):
    b, S, _ = FULL["old"] if hz == 60 else load(f"data/est_all30_{hz}.pkl"); q = []
    for s in ("strong", "range"):
        x = inf.daily(b, S[s]); q += [K * x["size"].mean(), *(K * decide.band(x["size"].to_numpy()[inf.draws(len(x))].mean(1), LV)), 200 * x["size"].mean() / x.loss.mean()]
    for s in ("strong", "range"):
        if hz == 60: r = T.loc[("new", s)]; q += [r["size"], r["sizeL"], r["sizeU"], r["pct"]]
        else: r = X[(X.horizon == hz) & (X.baseline == s)].iloc[0]; q += [r["size"], r["size_L"], r["size_U"], r["size_pct"]]
    rec.append([hz] + q)
out = []
for r in rec:
    v = [r[1 + 4 * j:5 + 4 * j] for j in range(4)]
    out.append(f"{r[0]} & " + " & ".join(f(u[0]) for u in v) + r"\\"); out.append(" & " + " & ".join(iv(u[1], u[2]) for u in v) + r"\\[3pt]")
    for j, k in enumerate(("old.strong", "old.range", "new.strong", "new.range")): put(f"h{r[0]}.{k}", f(v[j][0])); put(f"h{r[0]}.{k}.pct", f(v[j][3]))
(P / "tab_horizons.tex").write_text("\n".join(out)); print("\n".join(out))
cuts = [0, .5, 1, 1.5, 2, np.inf]; lab = ["below 0.5", "0.5 to 1", "1 to 1.5", "1.5 to 2", "2 or more"]; col = {}
for p, (b, S, _) in FULL.items():
    d = pd.DataFrame({"g": pd.cut(b.z.abs(), cuts, right=False, labels=lab), "t": S["time"]["size"], "r": S["range"]["size"]}); q = d.groupby("g", observed=True)
    col[p] = pd.DataFrame({"n": 100 * q.size() / len(d), "t": K * q.t.mean(), "r": K * q.r.mean(), "ct": 100 * q.t.sum() / d.t.sum()})
    put(f"{p}.strong.ct", f(col[p].ct.iloc[3:].sum(), 0))
z = pd.read_csv(R / "results/confirmation/exploratory_strength.csv"); assert np.allclose(z.time, col["new"].t)
(P / "tab_strength.tex").write_text("\n".join(" & ".join([l] + [v for p in ("old", "new") for v in (f(col[p].n[l], 1), f(col[p].t[l]), f(col[p].r[l]))]) + r"\\" for l in lab)); print((P / "tab_strength.tex").read_text())
B = J("appendix_barriers.json")
for k, n in (("published", "bp"), ("strong", "bs")):
    r, u = B[k], B[k]["unknown_as_0"]; put(f"{n}.gain", f"{1e3 * (r['brier']['base'] - r['brier']['extended']):.2f}"); put(f"{n}.base", f"{r['brier']['base']:.3f}")
    put(f"{n}.common", f(1e3 * u["all"]["common"])); put(f"{n}.common.i", iv(*(1e3 * np.array(u["common_interval"])))); put(f"{n}.flip", f(1e3 * u["all"]["flips"])); put(f"{n}.flip.i", iv(*(1e3 * np.array(u["flips_interval"])))); put("b.events", r["events"])
g_ = [B[k]["brier"]["base"] - B[k]["brier"]["extended"] for k in ("published", "strong")]; put("b.drop", f(100 * (1 - g_[1] / g_[0]), 0))
sim = pd.DataFrame([json.loads(l) for q in (R / "results/synthetic").glob("*.jsonl") for l in q.read_text().splitlines()])
for k in ("size", "direction", "none"):
    q = sim[sim.kind == k]; put("sim.n", len(q))
    for s in ("har", "range"):
        for c in ("size", "direction"): put(f"sim.{k}.{s}.{c}", f(q[f"{s}_{c}"].map(lambda v: v[0]).mean(), 3))
        put(f"sim.{k}.{s}.hits", int(q[f"{s}_size"].map(lambda v: v[1] > 0).sum()))
    put(f"sim.{k}.oracle", f(q.oracle_direction.mean(), 3))
q = sim[sim.kind == "size"]; m = [q[f"{s}_size"].map(lambda v: v[0]).mean() for s in ("har", "range")]; put("sim.absorbed", f(100 * (1 - m[1] / m[0]), 0))
for d_, k in (("before_halt_fix", "h0"), ("before_past_only_fix", "h1"), ("all30", "h2")):
    t = pd.read_csv(R / ("results/" + (d_ if d_ == "all30" else d_ + "/all30")) / "table3.csv").set_index("stage")
    for s in model.STAGES: put(f"{k}.{s}", f(t.size_pct[s]))

# figures -----------------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.serif": ["Palatino", "DejaVu Serif"], "mathtext.fontset": "custom", "mathtext.rm": "Palatino", "mathtext.it": "Palatino:italic", "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
def bar(a, x, e, lo, hi, c, mk="o", face=None, ms=5.5): a.errorbar(x, e, yerr=[[e - lo], [hi - e]], fmt=mk, ms=ms, mfc=face or c, mec=c, mew=1.1, ecolor=c, elinewidth=1, zorder=3)
fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.35), sharey=True)
for a, p, t in ((ax[0], "old", "2022–2024 (used for design)"), (ax[1], "new", "January 2025–September 2026")):
    a.axhline(0, color="#555555", lw=.8); a.axhline(1, color=GREY, lw=.8, ls=(0, (3, 2)))
    for i, s in enumerate(model.STAGES): r = T.loc[(p, s)]; bar(a, i - (.13 if p == "new" and s in ("time", "range") else 0), r.pct, r.pctL, r.pctU, SIZE)
    a.set_xticks(range(6), ["Last\nhour", "HAR", "HAR,\nhour of\nweek", "Strong,\nno\nrange", "Strong,\nwith\nrange", "Boosted\ntrees"], fontsize=8); a.set_xlim(-.5, 5.5); a.text(0, 1.03, t, transform=a.transAxes, fontsize=9.5)
for i, c in ((2, "size_pct_time"), (4, "size_pct_range")): r = H["nc"][c]; bar(ax[1], i + .17, r["estimate"], *r["interval"], SIZE, face="white")
ax[1].annotate("without 10–11\nOctober 2025", (2.22, H["nc"]["size_pct_time"]["estimate"] + .05), (2.75, 2.55), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.5, color=GREY))
ax[0].text(5.45, 2.3, "dashes: 1% of\nbaseline loss", fontsize=8, color="#666666", ha="right")
ax[0].set_ylabel("Size gain from adding the trend\n(% of baseline loss)", linespacing=1.4); fig.tight_layout(pad=.3, w_pad=1.6); fig.savefig(P / "figures/baselines.pdf")

Q = pd.read_csv(R / "results/confirmation/by_quarter.csv").set_index("g"); q4 = H["nc"]["quarter_2025Q4"]
fig, a = plt.subplots(figsize=(6.3, 3.2)); xs = [0, 1, 2, 3, 4.6, 5.6, 6.6]
for x, (n, r) in zip(xs, Q.iterrows()): a.plot([x, x], [r.range, r.time], color=GREY, lw=.8, zorder=1); a.plot(x, r.time, "o", ms=6, color=PALE, mec=SIZE, mew=.8); a.plot(x, r.range, "o", ms=6, color=SIZE)
x = 3.65; a.plot([x, x], [q4["range"], q4["time"]], color=GREY, lw=.8, ls=(0, (2, 2)), zorder=1); a.plot(x, q4["time"], "s", ms=5.5, mfc=PALE, mec=SIZE, mew=.8); a.plot(x, q4["range"], "s", ms=5.5, color=SIZE)
a.set_yscale("log"); a.set_ylim(.2, 50); a.set_yticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); a.minorticks_off(); a.set_xlim(-2.1, 7.1)
a.set_xticks(xs[:3] + [3, 3.65] + xs[4:], ["Q1", "Q2", "Q3", "Q4", "Q4*", "Q1", "Q2", "Q3"]); a.text(1.8, -.17, "2025", transform=a.get_xaxis_transform(), ha="center"); a.text(5.6, -.17, "2026", transform=a.get_xaxis_transform(), ha="center")
r = Q.iloc[0]; a.text(-.2, r.time, "HAR,\nhour of week", va="center", ha="right", fontsize=8); a.text(-.2, r.range, "strong baseline", va="center", ha="right", fontsize=8)
a.text(3.85, q4["time"] * 1.75, "Q4 without\n10–11 October", fontsize=8, va="center", ha="left")
a.set_ylabel("Size gain from adding the trend\n(log-score units × 10$^{3}$, log scale)", linespacing=1.6); fig.tight_layout(pad=.3); fig.savefig(P / "figures/quarters.pdf")

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5)); a = ax[0]
rows = [("2022–2024", H["old"], DIR), ("2025–2026", H["new"], DIR), ("2025–2026, without\n10–11 October 2025", H["nc"], "white")]
for i, (n, r, fc) in enumerate(rows):
    e = r["flip"]; a.errorbar(e["estimate_e3"], -i, xerr=[[e["estimate_e3"] - e["interval_e3"][0]], [e["interval_e3"][1] - e["estimate_e3"]]], fmt="D", ms=5, mfc=fc, mec=DIR, mew=1.1, ecolor=DIR, elinewidth=1)
a.axvline(0, color="#555555", lw=.8); a.axvline(H["new"]["flip_threshold_e3"], color=GREY, lw=.9, ls=(0, (3, 2))); a.text(H["new"]["flip_threshold_e3"] - .02, .46, "smallest size\nthat matters", fontsize=8, color="#666666", ha="right", va="center")
a.set_yticks([0, -1, -2], [r[0] for r in rows]); a.set_ylim(-2.5, .8); a.set_xlim(-.12, .8); a.set_xlabel("Sign-flipping part (log-score units × 10$^{3}$)")
a = ax[1]; k = 0; tick = []
for p, n in (("old", "2022–2024"), ("new", "2025–2026")):
    for c, z_ in (("bp_at_typical_trend", "typical trend"), ("bp_at_z_2", "|z| = 2")):
        e = S_[p][c]; a.errorbar(e[0], -k, xerr=[[e[0] - e[1]], [e[2] - e[0]]], fmt="D", ms=5, color=DIR, mew=1.1, elinewidth=1); tick.append(f"{n},\n{z_}"); k += 1
a.axvline(0, color="#555555", lw=.8)
for v in (-2, 2): a.axvline(v, color=GREY, lw=.9, ls=(0, (3, 2)))
a.set_yticks([0, -1, -2, -3], tick, fontsize=8); a.set_ylim(-3.5, .6); a.set_xlim(-3, 3); a.set_xlabel("Expected next-hour return (bp)"); fig.tight_layout(pad=.3, w_pad=1.5); fig.savefig(P / "figures/direction.pdf")
(P / "numbers.tex").write_text("".join(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n" for k, v in N.items()))
print(T[["loss", "pct", "pctL", "pctU", "flip", "r2", "r2L", "r2U"]].round(3)); print({k: v for k, v in N.items() if not k.startswith(("y20",))}); print(D)
