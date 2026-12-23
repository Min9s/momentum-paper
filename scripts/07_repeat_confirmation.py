"""Run the confirmatory analysis again and compare it with the published result.

The test itself was run once with confirm.py, which refuses to run again. This script calls the same frozen functions,
leaves results/confirmation/ alone, and writes to data/. It downloads the archive files (about 10 GB in all) if they are not there yet.
"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "scripts")]
import confirm

if __name__ == "__main__":
    assert (R / "plan/CODE_SHA256.txt").read_text() == confirm.manifest(), "the code differs from the frozen code"
    first = R / "data/confirmation"; work = first if not (first / "scores_60.pkl").exists() else R / "data/confirmation_repeat"
    out = work / "results"; out.mkdir(parents=True, exist_ok=True)
    new = confirm.run(*confirm.CFG["confirmation"], work, out)["primary"]; old = json.loads((R / "results/confirmation/hypotheses.json").read_text())["primary"]
    for n in ("size_time", "drop_time", "flip"):
        print(n, "published", round(old[n]["estimate_e3"], 6), "repeated", round(new[n]["estimate_e3"], 6))
    print("same decisions:", all(old[k] == new[k] for k in "abc"), "| largest difference:", max(abs(old[n]["estimate_e3"] - new[n]["estimate_e3"]) for n in ("size_time", "drop_time", "flip")))
