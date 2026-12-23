"""Turn one-minute bars through 2024 into hourly inputs, one file per contract."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import panel
D = Path(__file__).resolve().parents[1] / "data"
def one(s):
    f = panel.features(panel.read_minutes(D / "raw/1m" / s))
    if f is not None: f.to_pickle(D / f"features/{s}.pkl")
    return s, 0 if f is None else len(f), 0 if f is None else int(f.ends.sum())
if __name__ == "__main__":
    (D / "features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        r = list(ex.map(one, sorted(p.name for p in (D / "raw/1m").iterdir())))
    print(len(r), "contracts", sum(x[1] for x in r), "hours; empty:", [x[0] for x in r if not x[1]], "ends:", [x for x in r if x[2]])
