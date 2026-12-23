"""Rebuilding the paper's numbers and tables from results/ must give the committed files."""
import subprocess, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as t:
    subprocess.run([sys.executable, str(R / "scripts/11_figures_and_tables.py"), t], check=True, capture_output=True)
    names = ["numbers.tex"] + sorted(p.name for p in (R / "paper").glob("tab_*.tex")); assert len(names) == 6
    for n in names: assert (Path(t) / n).read_text() == (R / "paper" / n).read_text(), n
print("ok,", len(names), "files match")
