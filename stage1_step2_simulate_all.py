"""STEP 2: make the 10 simulation runs (no window, about 1 minute).

For each run s1 ... s10 (folder data/) it writes:
  reports.csv    every event message: sender, x, y, time, type (1 = accident, 2 = stop), batch, road,
                 and its cause (the real event that produced it = ground truth)
  beacons.csv    position and lane of every vehicle every second
  accidents.csv  the scheduled accidents (start, end, position)
"""
import os
import subprocess
import sys
import time

# ----------------------------- settings you can change -----------------------------
SEEDS = list(range(1, 11))   # runs 1-3 are used for tuning, 4-10 for the results
DURATION = 600               # simulated seconds per run
# -----------------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
t0 = time.time()
for s in SEEDS:
    print(f"run {s} ...", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "pg_run.py"), "--out", os.path.join(OUT, f"s{s}"),
                    "--seed", str(s), "--duration", str(DURATION)], check=True, cwd=HERE)
print(f"done in {time.time() - t0:.0f} s -> {OUT}")
