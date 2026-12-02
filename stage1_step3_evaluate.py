"""STAGE 1 - STEP 3: cluster the messages with VEMCA and E-VEMCA and compare with the ground truth (about 1 minute).

Methods (both with the same-street rule of the VEMCA paper): VEMCA as described in its paper, and E-VEMCA.
Each method is tuned on runs 1-3 (best mean ARI) and tested on runs 4-10.
Before clustering, exact duplicate messages are removed (as in VEMCA). Messages are clustered per 30 s batch.
Ground-truth cluster of a message = (batch, real cause, reported type).

Writes in data/:
  tuning.csv       ARI of every parameter setting on runs 1-3
  results.csv      ARI, NMI, pair precision / recall / F1 and number of clusters, per method and test run
  delta_sweep.csv  ARI of VEMCA and E-VEMCA for increasing delta
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from methods import vemca, evemca

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TUNE, TEST = [1, 2, 3], list(range(4, 11))

# ----------------------------- parameter grids (searched on runs 1-3) -----------------------------
METHODS = {
    "VEMCA":     (vemca,    [(d,) for d in [2, 5, 10, 20, 40, 60, 100]]),
    "E-VEMCA":   (evemca,   [(d, dt, bm) for d in [10, 20, 40, 60, 80, 100]
                             for dt in [1, 2, 5, 10, 20] for bm in [100, 200, 300, 400]]),
}
SWEEP = [5, 10, 20, 30, 40, 60, 80, 100]   # delta values for the delta sweep
# ---------------------------------------------------------------------------------------------------


def load(s):
    r = pd.read_csv(os.path.join(DATA, f"s{s}", "reports.csv")).drop_duplicates(["sender", "x", "y", "t", "type"])
    r["gt"] = r.batch.astype(str) + "_" + r.cause + "_t" + r.type.astype(str)
    r["road"] = r.road.str.replace("-", "|", regex=False)   # intersection 'Street #1-Street #2' -> both streets
    return r.sort_values("t_exact").reset_index(drop=True)


def cluster(r, fn, p):
    lab = np.empty(len(r), object)
    for b, d in r.groupby("batch"):
        lab[d.index] = [f"{b}_{x}" for x in fn(d, *p)]
    return lab.astype(str)


def pair_scores(t, p):
    iu = np.triu_indices(len(t), 1)
    st, sp = (t[:, None] == t[None])[iu], (p[:, None] == p[None])[iu]
    tp, fp, fn = np.sum(st & sp), np.sum(~st & sp), np.sum(st & ~sp)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def score(r, lab):
    t = np.asarray(r["gt"].astype(str))
    pr, rc, f1 = pair_scores(t, lab)
    return dict(ARI=adjusted_rand_score(t, lab), NMI=normalized_mutual_info_score(t, lab),
                pair_precision=pr, pair_recall=rc, pair_f1=f1,
                k_pred=len(set(lab)), k_true=len(set(t)))


if __name__ == "__main__":
    data = {s: load(s) for s in TUNE + TEST}

    # 1) tuning on runs 1-3
    best, tune = {}, []
    for name, (fn, grid) in METHODS.items():
        res = []
        for p in grid:
            a = np.mean([adjusted_rand_score(data[s]["gt"], cluster(data[s], fn, p)) for s in TUNE])
            res.append((a, p))
            tune.append(dict(method=name, params=str(p), ARI=round(a, 4)))
        best[name] = max(res)[1]
        print(f"tuned {name:10s} params={best[name]}  ARI(runs 1-3)={max(res)[0]:.3f}", flush=True)
    pd.DataFrame(tune).to_csv(os.path.join(DATA, "tuning.csv"), index=False)

    # 2) test on runs 4-10 with the tuned parameters
    rows = []
    for s in TEST:
        for name, (fn, _) in METHODS.items():
            x = score(data[s], cluster(data[s], fn, best[name]))
            x.update(run=s, method=name, params=str(best[name]), messages=len(data[s]))
            rows.append(x)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(DATA, "results.csv"), index=False)

    # 3) delta sweep: VEMCA and E-VEMCA (E-VEMCA keeps its tuned delta_t and B_max)
    ev = best["E-VEMCA"][1:]
    rows = []
    for s in TEST:
        for d in SWEEP:
            for name, fn, p in [("VEMCA", vemca, (d,)), ("E-VEMCA", evemca, (d,) + ev)]:
                x = score(data[s], cluster(data[s], fn, p))
                x.update(run=s, method=name, delta=d)
                rows.append(x)
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "delta_sweep.csv"), index=False)

    g = R.groupby("method", sort=False).ARI
    print("\nARI on test runs 4-10 (mean ± std):")
    for m in METHODS:
        print(f"  {m:10s} {g.mean()[m]:.3f} ± {g.std()[m]:.3f}")
