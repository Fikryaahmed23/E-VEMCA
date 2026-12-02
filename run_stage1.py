"""Run steps 2, 3 and 4 in one go (about 3-4 minutes).
Step 1 (watching the simulation) is separate: run stage1_step1_watch_simulation.py.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
for step in ["stage1_step2_simulate_all.py", "stage1_step3_evaluate.py", "stage1_step4_report.py"]:
    print(f"\n===== {step} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, step)], check=True, cwd=HERE)
print(f"\nStage 1 done in {time.time() - t0:.0f} s. Open results/stage1_results.xlsx")
