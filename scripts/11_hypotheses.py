"""Hypotheses on 2022-24 (already seen) and their power in a 638-day later sample."""
import json, pickle, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, decide, inference as inf
from concurrent.futures import ProcessPoolExecutor
K = 1e3; OUT, BIN = 1000, 1000

def intervals(args):
    """Percentile intervals on resampled 638-day samples: columns drop, size, flip."""
    seed, v = args; rng = np.random.default_rng(seed); n = len(v); rec = []
    for _ in range(OUT // 10):
        k = (rng.integers(0, n, 92)[:, None] + np.arange(7)) % n; w = v[k.ravel()[:638]]
        m = w[inf.draws(638, B=BIN, seed=int(rng.integers(1 << 30)))].mean(1)
        rec.append([[np.quantile(m, q, axis=0) for q in ((1 - l) / 2, 1 - (1 - l) / 2)] for l in (decide.LEVEL, .95)])
    return np.array(rec)                                   # draw x level x (low, high) x column

if __name__ == "__main__":
    b, S, _ = pickle.load(open(R / "data/est_all30_60.pkl", "rb")); x = decide.series(b, S)
    sigma = float(np.sqrt(b.y60).median()); thr = (2e-4 / sigma) ** 2       # 2 * delta_D
    f = R / "config/confirm.json"; c = json.loads(f.read_text()) if f.exists() else {}
    c.update(median_hourly_vol_bp=1e4 * sigma, flip_threshold=thr); f.write_text(json.dumps(c, indent=1))
    e = decide.evaluate(x, thr); (R / "results/all30/hypotheses.json").write_text(json.dumps(e, indent=1)); print(json.dumps(e, indent=1))
    yr = 2020 + (b.m.to_numpy() + 11) // 12; Y = {}
    for y in (2022, 2023, 2024):
        k = yr == y; w = decide.evaluate(decide.series(b[k].reset_index(drop=True), {s: v[k].reset_index(drop=True) for s, v in S.items()}), thr)
        Y[y] = {q: [round(w[q]["estimate_e3"], 3)] + [round(u, 3) for u in w[q]["interval_e3"]] for q in ("size_time", "drop_time", "flip")} | {q: w[q] for q in "abc"}; print(y, Y[y])
    (R / "results/all30/hypotheses_by_year.json").write_text(json.dumps(Y, indent=1))
    cols = ["size_time", "drop_time", "flip"]; est = x[cols].mean().to_numpy(); v = x[cols].to_numpy() - est
    with ProcessPoolExecutor(10) as ex:
        I = np.concatenate(list(ex.map(intervals, [(s, v) for s in range(10)])))
    rec = []
    for li, lev in enumerate((decide.LEVEL, .95)):
        lo, hi = I[:, li, 0], I[:, li, 1]
        for name, ea, eb, ec in (("estimates true", est[0], est[1], est[2]), ("size effects 75%, flip as estimated", .75 * est[0], .75 * est[1], est[2]),
                                 ("size effects 50%, flip half the threshold", est[0] / 2, est[1] / 2, thr / 2), ("no effect for a and b, flip at threshold", 0, 0, thr)):
            A, Bb, C = lo[:, 0] + ea > 0, lo[:, 1] + eb > 0, hi[:, 2] + ec < thr
            rec.append((round(lev, 4), name, A.mean(), Bb.mean(), C.mean(), (A & Bb & C).mean()))
    P = pd.DataFrame(rec, columns=["interval level", "truth", "a", "b", "c", "all three"]); P.to_csv(R / "results/all30/power_hypotheses.csv", index=False); print(P.round(3).to_string())
