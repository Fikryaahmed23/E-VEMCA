"""STEP 1: watch one simulation run in a window.

In VS Code press "Run Python File". A window opens with the original VEMCA simulator: two crossing roads,
cars, traffic lights, and the scheduled accidents (red circles). The top line shows the simulated time,
the 30 s batch, the active accidents and the number of event messages sent so far.
Close the window to stop early.

The data of this run go to data/watch_run/ and are NOT used in the results
(the results use the runs of step 2, which are identical but made without a window).
"""
import os
import subprocess
import sys

# ----------------------------- settings you can change -----------------------------
SEED = 1          # which run to show (1 to 10 are the runs used in the results)
DURATION = 600    # simulated seconds
SPEED = 2         # 1 = real time, 2 = twice as fast, 5 = five times as fast
# -----------------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, "data", "watch_run")
subprocess.run([sys.executable, os.path.join(HERE, "pg_run.py"), "--out", out, "--seed", str(SEED),
                "--duration", str(DURATION), "--show", "--speed", str(SPEED)], check=True, cwd=HERE)
print(f"Saved: {out}")
