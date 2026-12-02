"""STAGE 2 - STEP 2: make the SUMO runs (no window; about 1 minute per run, 14 runs).

Two traffic scenarios on the El-Tahrir network (Cairo, from OpenStreetMap):
  congested : one new vehicle every 2.2 s (about 1,640 vehicles per hour)
  free-flow : one new vehicle every 3.0 s (about 1,200 vehicles per hour)
Each run lasts 3,600 s and has 12 incidents (accidents and hazards, 90-240 s), injected through TraCI.

For each run (folder data_sumo/<scenario>/sN) it writes:
  fcd.parquet     position, speed and edge of every vehicle every second (= the beacons)
  incidents.csv   the incidents: type (1 = accident, 2 = hazard), position, start, end
  summary.csv     vehicles running, mean speed, halting vehicles, per second
Runs that already exist are skipped.
"""
import os
import subprocess
import sys
import time

# ----------------------------- settings you can change -----------------------------
SCENARIOS = {"congested": 2.2, "free-flow": 3.0}   # seconds between two new vehicles
SEEDS = list(range(1, 8))                          # runs 1-2 are used for tuning, 3-7 for the results
# -----------------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "sumo", "tahrir.net.xml")
t0 = time.time()
for sc, period in SCENARIOS.items():
    for s in SEEDS:
        out = os.path.join(HERE, "data_sumo", sc, f"s{s}")
        if os.path.exists(os.path.join(out, "fcd.parquet")):
            print(f"{sc} run {s}: exists, skipped")
            continue
        print(f"{sc} run {s} ...", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "sumo_sim.py"), "--net", NET, "--out", out,
                        "--seed", str(s), "--period", str(period), "--end", "3600", "--incidents", "12"],
                       check=True, cwd=HERE)
print(f"done in {time.time() - t0:.0f} s")
