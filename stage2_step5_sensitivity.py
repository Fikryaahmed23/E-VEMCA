"""STAGE 2 - STEP 5: sensitivity of E-VEMCA to its thresholds (about 5 minutes). Needs stage2_step3_evaluate.py.

Congested scenario, 20% colluding attackers, test runs 3-7, beacon validation with its tuned parameters.
  (a) delta_t from 5 to 100 s, for delta = 10, 20, 30 and 40 m   (B_max as tuned)
  (b) delta from 5 to 100 m, with delta_t and B_max as tuned

Writes data_sumo/stage2_sensitivity.csv
"""
import os
import time
import pandas as pd
from methods import evemca
from sumo_messages import generate
from validation import cluster_batches, validate_all, metrics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_sumo")

# ----------------------------- settings you can change -----------------------------
SCENARIO = "congested"
TEST = [3, 4, 5, 6, 7]
DELTAS_A = [10, 20, 30, 40]
DELTA_TS = [5, 10, 15, 20, 30, 40, 60, 80, 100]
DELTAS_B = [5, 10, 20, 30, 40, 50, 60, 80, 100]
# -----------------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.time()
    R = pd.read_csv(os.path.join(DATA, "stage2_results.csv"))
    q = R[(R.scenario == SCENARIO) & (R.method == "E-VEMCA") & (R.validation == "beacon")].iloc[0]
    d0, dt0, bmax = eval(q.cparams)
    vp = eval(q.vparams)
    print(f"tuned E-VEMCA: delta={d0}, delta_t={dt0}, B_max={bmax}; beacon rule {vp}")
    grid = [("delta_t", d, dt, bmax) for d in DELTAS_A for dt in DELTA_TS] + \
           [("delta", d, dt0, bmax) for d in DELTAS_B]
    rows = []
    for s in TEST:
        p = os.path.join(DATA, SCENARIO, f"s{s}")
        fcd, inc = pd.read_parquet(os.path.join(p, "fcd.parquet")), pd.read_csv(os.path.join(p, "incidents.csv"))
        m = generate(fcd, inc, rho=0.2, sigma=3.0, seed=1000 + s, mode="colluding")[0]   # same messages as step 3
        for sweep, d, dt, b in grid:
            x = metrics(m, *validate_all(m, fcd, cluster_batches(m, evemca, (d, dt, b)), "beacon", vp))
            x.update(sweep=sweep, run=s, delta=d, delta_t=dt, b_max=b)
            rows.append(x)
        print(f"  run {s} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "stage2_sensitivity.csv"), index=False)
    print(f"done in {time.time() - t0:.0f} s")
