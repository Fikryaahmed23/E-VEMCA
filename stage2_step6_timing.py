"""STAGE 2 - STEP 6: processing time of E-VEMCA (about 1 minute). Needs stage2_step3_evaluate.py.

Measures, on runs 3-5 with 20% colluding attackers and the tuned parameters, the wall-clock time of
  (1) the clustering alone (Algorithms 1-2), and
  (2) clustering + beacon validation (Algorithms 1-3), including the search of the beacons of each batch,
  and, for comparison, (3) the clustering time of ST-DBSCAN with its tuned parameters,
divided by the number of messages. One CPU core, plain Python; message generation and file loading are not timed.
Writes data_sumo/stage2_timing.csv
"""
import os
import time
import pandas as pd
from methods import evemca, stdbscan
from sumo_messages import generate
from validation import cluster_batches, validate_all

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_sumo")
RUNS = [3, 4, 5]

if __name__ == "__main__":
    R = pd.read_csv(os.path.join(DATA, "stage2_results.csv"))
    rows = []
    for sc in ["congested", "free-flow"]:
        q = R[(R.scenario == sc) & (R.method == "E-VEMCA") & (R.validation == "beacon")].iloc[0]
        cp, vp = eval(q.cparams), eval(q.vparams)
        sp = eval(R[(R.scenario == sc) & (R.method == "ST-DBSCAN")].cparams.iloc[0])
        for s in RUNS:
            p = os.path.join(DATA, sc, f"s{s}")
            fcd, inc = pd.read_parquet(os.path.join(p, "fcd.parquet")), pd.read_csv(os.path.join(p, "incidents.csv"))
            m = generate(fcd, inc, rho=0.2, sigma=3.0, seed=1000 + s, mode="colluding")[0]
            t0 = time.perf_counter()
            cl = cluster_batches(m, evemca, cp)
            t1 = time.perf_counter()
            validate_all(m, fcd, cl, "beacon", vp)
            t2 = time.perf_counter()
            cluster_batches(m, stdbscan, sp)
            t3 = time.perf_counter()
            rows.append(dict(scenario=sc, run=s, messages=len(m), batches=m.batch.nunique(),
                             clustering_ms_per_msg=1000 * (t1 - t0) / len(m), total_ms_per_msg=1000 * (t2 - t0) / len(m),
                             stdbscan_clustering_ms_per_msg=1000 * (t3 - t2) / len(m)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(DATA, "stage2_timing.csv"), index=False)
    print(T.groupby("scenario")[["messages", "clustering_ms_per_msg", "total_ms_per_msg",
                                 "stdbscan_clustering_ms_per_msg"]].mean().round(3))
