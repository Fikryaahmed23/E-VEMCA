"""STAGE 2 - STEP 7 (optional check, about 40 minutes on 2 cores): beacon validation with IDENTICAL parameters.

In step 3 the validation parameters are tuned separately for each clustering method. This step repeats the beacon
validation on the test runs (3-7, all attacker shares > 0, both attack modes) with the same parameters for all
methods, using each of the tuned beacon parameter sets of the scenario in turn, so that the clustering methods are
compared under exactly the same validation.
Writes data_sumo/stage2_same_validation.csv and prints F1-scores at rho = 0.2 (colluding).
"""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import stage2_step3_evaluate as S3
from validation import cluster_batches, validate_all, metrics
from sumo_messages import generate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_sumo")


def job(sc):
    R = pd.read_csv(os.path.join(DATA, "stage2_results.csv"))
    R = R[R.scenario == sc]
    cp = {m: eval(R[R.method == m].cparams.iloc[0]) for m in S3.FN}
    vps = sorted({eval(v) for v in R[R.validation == "beacon"].vparams})
    rows = []
    for s, rho, mode in itertools.product(S3.TEST, [r for r in S3.RHOS if r > 0], S3.MODES):
        fcd, inc = S3.load(sc, s)
        m = generate(fcd, inc, rho=rho, sigma=S3.SIGMA, seed=1000 + s, mode=mode)[0]
        for name, fn in S3.FN.items():
            cl = cluster_batches(m, fn, cp[name])
            for vp in vps:
                x = metrics(m, *validate_all(m, fcd, cl, "beacon", vp))
                x.update(scenario=sc, run=s, rho=rho, attack=mode, method=name, vparams=str(vp))
                rows.append(x)
    print(f"  {sc} done", flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(min(2, os.cpu_count() or 1)) as ex:
        out = list(ex.map(job, S3.SCENARIOS))
    D = pd.DataFrame([r for rows in out for r in rows])
    D.to_csv(os.path.join(DATA, "stage2_same_validation.csv"), index=False)
    q = D[(D.rho == 0.2) & (D.attack == "colluding")]
    print((100 * q.groupby(["scenario", "vparams", "method"]).f1.mean()).round(1).unstack())
