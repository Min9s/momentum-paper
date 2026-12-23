"""Choose the 30 most traded contracts at each month start, 2021-24."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import universe
qv = universe.daily_volume(R / "data/raw/1d", "2024-12-31")
u, last = universe.choose(qv, "2021-01-01", "2024-12-01")
u.to_csv(R / "results/universe.csv", index=False)
g = u.groupby("symbol").month.agg(["min", "max", "count"]); g["last_trade"] = last[g.index]
g.to_csv(R / "results/universe_symbols.csv")
print(len(g), "contracts ever chosen; stopped before 2024-12-31:", list(g.index[g.last_trade < "2024-12-31"]))
