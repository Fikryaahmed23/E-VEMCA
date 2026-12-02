"""Run Stage 2 (SUMO) steps 2-6, step 8 and the paper figures in one go (about 1 hour; runs that already exist are skipped).
Step 1 (watching SUMO) is separate: run stage2_step1_watch_sumo.py."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
for step in ["stage2_step2_simulate_all.py", "stage2_step3_evaluate.py", "stage2_step4_report.py",
             "stage2_step5_sensitivity.py", "stage2_step6_timing.py", "stage2_step8_message_classes.py",
             "make_paper_figures.py"]:
    print(f"\n===== {step} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, step)], check=True, cwd=HERE)
print(f"\nStage 2 done in {time.time() - t0:.0f} s. Open results/stage2_results.xlsx")
