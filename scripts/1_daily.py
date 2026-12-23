"""List every USDT contract in the archive and download its daily bars through 2024."""
import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive as a
from concurrent.futures import ThreadPoolExecutor
syms = [s for s in a.symbols() if re.search(r"USDT(_?SETTLED)*$", s)]
with ThreadPoolExecutor(24) as ex:
    ms = dict(zip(syms, ex.map(lambda s: a.months(s, "1d"), syms)))
ms = {s: m for s, m in ms.items() if m}
(a.ROOT / "daily_months.json").write_text(json.dumps(ms, ensure_ascii=False))
print(len(syms), "USDT names;", len(ms), "with files through 2024;", sum(map(len, ms.values())), "files", flush=True)
a.fetch_all([(s, "1d", m) for s, v in ms.items() for m in v])
print("done")
