"""Download one-minute bars through 2024 for every contract ever chosen, plus the ten earlier contracts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive as a, pandas as pd
from concurrent.futures import ThreadPoolExecutor
TEN = "BTC ETH SOL BNB XRP ADA DOGE LINK LTC AVAX".split()
u = pd.read_csv(a.ROOT.parent / "results/contracts_2021_2024.csv")
syms = sorted(set(u.symbol) | {t + "USDT" for t in TEN})
with ThreadPoolExecutor(24) as ex:
    ms = dict(zip(syms, ex.map(lambda s: [m for m in a.months(s, "1m") if m >= "2020-12"], syms)))
jobs = [(s, "1m", m) for s, v in ms.items() for m in v]
print(len(syms), "contracts", len(jobs), "files", flush=True)
a.fetch_all(jobs)
print("done")
