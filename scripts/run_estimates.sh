#!/bin/sh
# Two jobs at a time keep memory within bounds.
cd "$(dirname "$0")/.."
.venv/bin/python scripts/5_estimate.py all30 60 all > data/all60.log 2>&1 &
(.venv/bin/python scripts/5_estimate.py ten 60 all > data/ten60.log 2>&1; .venv/bin/python scripts/5_estimate.py all30 15 range > data/all15.log 2>&1; .venv/bin/python scripts/5_estimate.py all30 30 range > data/all30.log 2>&1) &
wait
for h in 120 240; do .venv/bin/python scripts/5_estimate.py all30 $h range > data/all$h.log 2>&1 & done; wait; echo finished
