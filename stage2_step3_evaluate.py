"""STAGE 2 - STEP 3: messages, attackers, clustering and validation on the SUMO runs (about 30-60 minutes;
it uses several CPU cores). Needs stage2_step2_simulate_all.py.

Messages (sumo_messages.py): every vehicle within 100 m of an active incident reports it every 5 s, with GPS noise
(sigma = 3 m) and a 2% chance of reporting the wrong type. A share rho of all vehicles is malicious: near a real
incident it reports the wrong type, and it reports false (phantom) events, either colluding (all attackers near the
same phantom report it) or independent (each attacker invents its own).

Methods: VEMCA, E-VEMCA, K-Means, ST-DBSCAN, each with two validation rules (majority, beacon).
Protocol, separately for each scenario and method:
  1. clustering parameters: best mean ARI on runs 1-2 (rho = 0.2, colluding);
  2. validation parameters: best mean message-level F1 on runs 1-2 (same messages), per rule;
  3. test on runs 3-7 for rho = 0, 0.1, 0.2, 0.3, 0.4 and both attack modes, with all parameters fixed.

Writes in data_sumo/:  stage2_tuning.csv, stage2_results.csv
"""
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from methods import vemca, evemca, kmeans, stdbscan
from sumo_messages import generate
from validation import cluster_batches, labels_of, validate_all, metrics, true_groups
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_sumo")

# ----------------------------- settings you can change -----------------------------
SCENARIOS = ["congested", "free-flow"]
TUNE, TEST = [1, 2], [3, 4, 5, 6, 7]
RHOS = [0.0, 0.1, 0.2, 0.3, 0.4]          # share of malicious vehicles
MODES = ["colluding", "independent"]
SIGMA = 3.0                                # GPS noise (m)
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))   # CPU cores used in parallel
CGRID = {                                  # clustering parameters searched on runs 1-2
    "VEMCA": [(d,) for d in [10, 20, 30, 50, 75, 100]],                                        # delta (m)
    "E-VEMCA": [(d, dt, b) for d in [20, 50, 75] for dt in [10, 15, 30] for b in [100, 150]],   # delta, delta_t (s), B_max
    "K-Means": [()],                                                                           # k by silhouette
    "ST-DBSCAN": [(e1, e2, m) for e1 in [50, 75, 100] for e2 in [15, 30] for m in [2, 3]],      # eps1 (m), eps2 (s), minPts
}
VGRID = {                                  # validation parameters searched on runs 1-2
    "majority": [(mm,) for mm in [1, 2, 3, 4, 5]],                                             # m_min
    "beacon": [(mm, tau, r, dw) for mm in [2, 3, 4] for tau in [0.3, 0.5, 0.7]                 # m_min, tau,
               for r in [50, 100, 150] for dw in [2, 5]],                                       # r_obs (m), t_dw (s)
}
# -----------------------------------------------------------------------------------

FN = {"VEMCA": vemca, "E-VEMCA": evemca, "K-Means": kmeans, "ST-DBSCAN": stdbscan}


def load(sc, s):
    p = os.path.join(DATA, sc, f"s{s}")
    return pd.read_parquet(os.path.join(p, "fcd.parquet")), pd.read_csv(os.path.join(p, "incidents.csv"))


def job(sc, name):
    t0 = time.time()
    fn = FN[name]
    data = {s: load(sc, s) for s in TUNE + TEST}
    tm = {s: generate(*data[s], rho=0.2, sigma=SIGMA, seed=100 + s)[0] for s in TUNE}
    tune = []
    # 1) clustering parameters (ARI)
    res = []
    for p in CGRID[name]:
        a = np.mean([adjusted_rand_score(true_groups(tm[s]), labels_of(tm[s], cluster_batches(tm[s], fn, p))) for s in TUNE])
        res.append((a, p))
        tune.append(dict(scenario=sc, method=name, step="clustering (ARI)", params=str(p), score=round(a, 4)))
    cp = max(res)[1]
    # 2) validation parameters (F1)
    cl = {s: cluster_batches(tm[s], fn, cp) for s in TUNE}
    vp = {}
    for rule, grid in VGRID.items():
        res = []
        for g in grid:
            f1 = np.mean([metrics(tm[s], *validate_all(tm[s], data[s][0], cl[s], rule, g))["f1"] for s in TUNE])
            res.append((f1, g))
            tune.append(dict(scenario=sc, method=name, step=f"{rule} rule (F1)", params=str(g), score=round(f1, 4)))
        vp[rule] = max(res)[1]
    # 3) test
    rows = []
    for s, rho, mode in itertools.product(TEST, RHOS, MODES):
        if rho == 0 and mode == "independent":
            continue                                   # no attackers: both modes are the same
        m = generate(*data[s], rho=rho, sigma=SIGMA, seed=1000 + s, mode=mode)[0]
        c = cluster_batches(m, fn, cp)
        for rule in VGRID:
            x = metrics(m, *validate_all(m, data[s][0], c, rule, vp[rule]))
            x.update(scenario=sc, run=s, rho=rho, attack=mode, method=name, validation=rule,
                     cparams=str(cp), vparams=str(vp[rule]))
            rows.append(x)
    print(f"  {sc:9s} {name:9s} done in {time.time() - t0:.0f} s  (clustering {cp}, majority {vp['majority']}, "
          f"beacon {vp['beacon']})", flush=True)
    return tune, rows


def main():
    t_start = time.time()
    jobs = list(itertools.product(SCENARIOS, FN))
    print(f"{len(jobs)} jobs on {WORKERS} cores ...", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(job, *zip(*jobs)))
    pd.DataFrame([r for t, _ in out for r in t]).to_csv(os.path.join(DATA, "stage2_tuning.csv"), index=False)
    pd.DataFrame([r for _, rows in out for r in rows]).to_csv(os.path.join(DATA, "stage2_results.csv"), index=False)
    print(f"Stage 2 evaluation done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
