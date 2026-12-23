"""One command for the later sample.

  confirm.py --rehearse                       run everything with 2024 standing in for the later sample
  confirm.py --open --commit URL              January 2025 to September 2026, once

Scores are written only at the end. An error prints its type and place, not data.
"""
import argparse, gc, hashlib, json, pickle, re, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd
import archive, decide, inference as inf, model, panel, universe
CFG = json.loads((R / "config/confirm.json").read_text()); RAW = R / "data/raw"
FROZEN = ["src/*.py", "scripts/confirm.py", "config/*.json", "requirements.txt"]
REPO = "https://github.com/Min9s/momentum-paper"
TEN = [t + "USDT" for t in "BTC ETH SOL BNB XRP ADA DOGE LINK LTC AVAX".split()]

def manifest():
    files = sorted(p for g in FROZEN for p in R.glob(g))
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(R)}\n" for p in files)

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def one(job):
    symbol, work, end = job
    f = panel.features(panel.read_minutes(RAW / "1m" / symbol, end=end))
    if f is not None:
        f.to_pickle(work / "features" / f"{symbol}.pkl")
    return symbol, f is not None

def prepare(last_month, work):
    """Daily bars, universe, minute bars, hourly inputs."""
    archive.LAST_MONTH = last_month; (work / "features").mkdir(parents=True, exist_ok=True)
    names = [s for s in archive.symbols() if s.endswith("USDT")]
    with ThreadPoolExecutor(24) as ex:
        ms = dict(zip(names, ex.map(lambda s: archive.months(s, "1d"), names)))
    archive.fetch_all([(s, "1d", m) for s, v in ms.items() for m in v]); say("daily bars ready:", sum(map(bool, ms.values())), "contracts")
    last_day = (pd.Period(last_month) .end_time).strftime("%Y-%m-%d")
    qv = universe.daily_volume(RAW / "1d", last_day)
    u, _ = universe.choose(qv, "2021-01-01", last_month + "-01", CFG["contracts"]); u.to_csv(work / "universe.csv", index=False)
    unknown = set(u.symbol) - set(json.loads((R / "config/known_names.json").read_text()))
    if unknown:
        raise RuntimeError("a chosen contract is missing from the frozen name list")
    syms = sorted(set(u.symbol) | {"BTCUSDT"})
    with ThreadPoolExecutor(24) as ex:
        mm = dict(zip(syms, ex.map(lambda s: [m for m in archive.months(s, "1m") if m >= "2020-12"], syms)))
    archive.fetch_all([(s, "1m", m) for s, v in mm.items() for m in v]); say("minute bars ready:", len(syms), "contracts")
    end = pd.Timestamp(last_day) + pd.Timedelta(days=1)
    with ProcessPoolExecutor(8) as ex:
        done = dict(ex.map(one, [(s, work, end) for s in syms]))
    say("inputs ready")
    return u, [s for s in syms if done[s]]

def panel_rows(u, syms, work):
    u = u.assign(m=(u.month.str[:4].astype(int) - 2020) * 12 + u.month.str[5:].astype(int) - 12, v=True)
    mem = u.pivot(index="m", columns="symbol", values="v").reindex(range(int(u.m.max()) + 1)).notna()
    return model.assemble({s: pd.read_pickle(work / "features" / f"{s}.pkl") for s in syms}, mem)

def table(b, S):
    rec = []
    for s, v in S.items():
        x = inf.daily(b, v); r = {"baseline": s, "loss": x["loss"].mean(), "size_pct": 200 * x["size"].mean() / x["loss"].mean(),
             "log_mse_gain_pct": 100 * x.log_mse_gain.mean() / x.log_mse.mean()}
        for c in ("size", "size_r2", "direction", "flip", "flip_skip"):
            e, lo, hi, se = inf.interval(x[c], level=decide.LEVEL); r |= {c: 1e3 * e, c + "_L": 1e3 * lo, c + "_U": 1e3 * hi, c + "_se": 1e3 * se}
        rec.append(r)
    return pd.DataFrame(rec)

def groups(b, S, key):
    d = pd.DataFrame({"g": np.asarray(key), "time": S["time"]["size"], "range": S["range"]["size"], "loss": S["range"]["loss"], "flip": S["range"]["flip"]})
    t = d.groupby("g").mean() * [1e3, 1e3, 1, 1e3]; t["n"] = d.groupby("g").size(); t["drop"] = t.time - t.range
    return t

def score(b, S, out):
    thr = CFG["flip_threshold"]; day = pd.Timestamp("2020-12-01") + pd.to_timedelta(b.day, unit="D")
    keep = ~day.dt.strftime("%Y-%m-%d").isin(CFG["exposed_days"]); calm = b.miss1h <= 3
    cut = lambda k: (b[k].reset_index(drop=True), {s: v[k.to_numpy()].reset_index(drop=True) for s, v in S.items()})
    res = {"primary": decide.evaluate(decide.series(b, S), thr)}
    if not keep.all():
        res["without_exposed_days"] = decide.evaluate(decide.series(*cut(keep)), thr)
    big = S["time"]["size"].abs().idxmax(); res["without_largest_hour"] = decide.evaluate(decide.series(*cut(pd.Series(b.index != big))), thr)
    res["largest_hour"] = {"contract": b.asset[big], "time": str(pd.Timestamp("2020-12-01") + pd.Timedelta(hours=int(b.hour[big])))}
    res["without_trade_endings"] = decide.evaluate(decide.series(*cut(~b.ends)), thr)
    for n in (1, 14, 28):
        res[f"block_{n}_days"] = decide.evaluate(decide.series(b, S), thr, block=n)
    res["without_hours_after_a_halt"] = decide.evaluate(decide.series(*cut(calm)), thr)
    res["rows"] = {"all": len(b), "exposed_days": int((~keep).sum()), "after_a_halt": int((~calm).sum()), "trade_ends_within_hour": int(b.ends.sum()), "contracts": int(b.asset.nunique())}
    res["conclusion_from"] = "without_exposed_days" if "without_exposed_days" in res and any(res["primary"][k] != res["without_exposed_days"][k] for k in "abc") else "primary"
    (out / "hypotheses.json").write_text(json.dumps(res, indent=1)); table(b, S).to_csv(out / "table3.csv", index=False)
    groups(b, S, b.asset).to_csv(out / "by_contract.csv"); groups(b, S, day.dt.to_period("Q").astype(str)).to_csv(out / "by_quarter.csv")
    groups(b, S, b.asset.isin(TEN).map({True: "earlier ten", False: "others"})).to_csv(out / "by_group.csv")
    groups(b, S, pd.cut(b.z.abs(), [0, .5, 1, 1.5, 2, np.inf], right=False).astype(str)).to_csv(out / "exploratory_strength.csv")
    return res

def run(first_month, last_month, work, out):
    u, syms = prepare(last_month, work); d, names = panel_rows(u, syms, work); say("panel ready:", len(names), "contracts")
    first = (int(first_month[:4]) - 2020) * 12 + int(first_month[5:]) - 12
    b, S, coef = model.run(d, len(names), h=60, first_test=first); b["asset"] = [names[i] for i in b.a]
    pickle.dump((b, S, coef), open(work / "scores_60.pkl", "wb")); say("one-hour forecasts ready"); rec = []
    for h in (15, 30, 120, 240):
        gc.collect(); bb, SS, _ = model.run(d, len(names), h=h, stages=["time", "strong", "range"], first_test=first)
        rec.append(table(bb, SS).assign(horizon=h)); say("horizon", h, "ready")
    res = score(b, S, out); pd.concat(rec).to_csv(out / "exploratory_horizons.csv", index=False)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true"); g.add_argument("--open", action="store_true"); g.add_argument("--manifest", action="store_true")
    ap.add_argument("--commit"); a = ap.parse_args()
    if a.manifest:
        (R / "plan/CODE_SHA256.txt").write_text(manifest()); print(hashlib.sha256(manifest().encode()).hexdigest()); sys.exit()
    kind = "rehearsal" if a.rehearse else "confirmation"; out, work = R / "results" / kind, R / "data" / kind; lock = out / "OPENED.json"
    if a.open:
        git = lambda *c: subprocess.run(["git", *c], cwd=R, capture_output=True, text=True).stdout.strip()
        problems = [m for bad, m in ((a.commit != f"{REPO}/commit/{git('rev-parse', 'HEAD')}" or git("remote", "get-url", "origin") != REPO + ".git" or git("rev-parse", "origin/main") != git("rev-parse", "HEAD"),
             "give the GitHub address of the current commit, after pushing it"),
            (not (R / "plan/CODE_SHA256.txt").exists() or (R / "plan/CODE_SHA256.txt").read_text() != manifest(), "code differs from the frozen manifest"),
            (bool(git("status", "--porcelain")), "commit or remove local changes first"), ((out / "hypotheses.json").exists(), "scores already exist; the sample opens once")) if bad]
        if problems:
            sys.exit("Not opened: " + "; ".join(problems))
        out.mkdir(parents=True, exist_ok=True); log = json.loads(lock.read_text()) if lock.exists() else []
        log.append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit_url": a.commit, "commit": git("rev-parse", "HEAD")}); lock.write_text(json.dumps(log, indent=1))
    out.mkdir(parents=True, exist_ok=True); first, last = CFG[kind]
    try:
        res = run(first, last, work, out)
    except Exception as e:
        t = traceback.extract_tb(e.__traceback__)[-1]; sys.exit(f"{type(e).__name__} at {Path(t.filename).name}:{t.lineno}. No score was shown.")
    p = res[res["conclusion_from"]]; print("sample", first, last, "| conclusion from", res["conclusion_from"])
    for k, n in (("a", "size_time"), ("b", "drop_time"), ("c", "flip")):
        print(k, "holds" if p[k] else "does not hold", n, round(p[n]["estimate_e3"], 4), [round(v, 4) for v in p[n]["interval_e3"]])
    print("absorbed", p["absorbed_from_time"], "\nresidual size", p["size_pct_range"], p["residual_size_vs_1pct"], "\nall three:", p["all_three"])
