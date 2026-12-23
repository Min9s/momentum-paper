"""Forecast every hour of 2022-24 with each volatility baseline, with and without the trend.

Usage: 05_estimate_2022_2024.py [HORIZON ...]    default: 60 15 30 120 240 minutes, one after another
"""
import gc, pickle, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import pandas as pd, model
u = pd.read_csv(R / "results/contracts_2021_2024.csv"); u["m"] = (u.month.str[:4].astype(int) - 2020) * 12 + u.month.str[5:].astype(int) - 12
mem = u.assign(v=True).pivot(index="m", columns="symbol", values="v").reindex(range(49)).notna()
fr = {s: pd.read_pickle(R / f"data/features/{s}.pkl") for s in sorted(set(mem) | {"BTCUSDT"})}
d, names = model.assemble(fr, mem); del fr
for h in [int(x) for x in sys.argv[1:]] or [60, 15, 30, 120, 240]:
    gc.collect(); b, s, c = model.run(d, len(names), h=h, stages=model.STAGES if h == 60 else ["strong", "range"])
    b["asset"] = [names[i] for i in b.a]
    pickle.dump((b, s, c), open(R / f"data/scores_2022_2024_{h}.pkl", "wb")); print(h, "minutes:", len(b), "forecasts,", b.asset.nunique(), "contracts", flush=True)
