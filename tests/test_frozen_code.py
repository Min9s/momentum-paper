"""The files that decide the confirmatory result must match the hashes fixed in plan/ before the sample was opened."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import confirm
assert (R / "plan/CODE_SHA256.txt").read_text() == confirm.manifest()
print("ok, frozen code unchanged")
