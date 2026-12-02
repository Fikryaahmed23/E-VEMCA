"""STAGE 2 - STEP 1: watch one SUMO run of the El-Tahrir network (optional).

In VS Code press "Run Python File". The SUMO window (sumo-gui) opens and the run starts by itself.
Accident vehicles turn red when they stop; hazards slow one lane of a street.
You can zoom with the mouse wheel and change the speed with the "Delay" box at the top.
Close the window to stop.

The data of this run go to data_sumo/watch_run/ and are NOT used in the results.
"""
import os
import subprocess
import sys

# ----------------------------- settings you can change -----------------------------
SCENARIO = "congested"   # "congested" (one vehicle every 2.2 s) or "free-flow" (one every 3.0 s)
SEED = 1                 # 1 to 7 are the runs used in the results
DURATION = 1200          # simulated seconds (the result runs use 3600)
DELAY = 50               # ms per simulated second in the window (0 = as fast as possible)
# -----------------------------------------------------------------------------------

PERIOD = {"congested": 2.2, "free-flow": 3.0}[SCENARIO]
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, "data_sumo", "watch_run")
subprocess.run([sys.executable, os.path.join(HERE, "sumo_sim.py"), "--net", os.path.join(HERE, "sumo", "tahrir.net.xml"),
                "--out", out, "--seed", str(SEED), "--period", str(PERIOD), "--end", str(DURATION),
                "--gui", "--delay", str(DELAY)], check=True, cwd=HERE)
print(f"Saved: {out}")
