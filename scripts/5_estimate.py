"""Estimate every stage. Usage: 5_estimate.py {all30|ten} HORIZON {all|range}"""
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, model
R = Path(__file__).resolve().parents[1]; which, h, st = sys.argv[1], int(sys.argv[2]), sys.argv[3]
TEN = [t + "USDT" for t in "BTC ETH SOL BNB XRP ADA DOGE LINK LTC AVAX".split()]
u = pd.read_csv(R / "results/universe.csv"); u["m"] = (u.month.str[:4].astype(int) - 2020) * 12 + u.month.str[5:].astype(int) - 12
if which == "ten":
    mem = pd.DataFrame(True, index=range(49), columns=TEN); mem.iloc[0] = False
else:
    mem = u.assign(v=True).pivot(index="m", columns="symbol", values="v").reindex(range(49)).notna()
fr = {s: pd.read_pickle(R / f"data/features/{s}.pkl") for s in sorted(set(mem) | {"BTCUSDT"})}
d, names = model.assemble(fr, mem)
b, s, c = model.run(d, len(names), h=h, stages=model.STAGES if st == "all" else ["strong", "range"])
b["asset"] = [names[i] for i in b.a]
pickle.dump((b, s, c), open(R / f"data/est_{which}_{h}.pkl", "wb"))
print(which, h, len(d), "rows", len(b), "test rows", b.asset.nunique(), "assets")
