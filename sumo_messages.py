"""Generate V2X event messages from a SUMO run (fcd.parquet + incidents.csv). Used by stage2_step3_evaluate.py.

Message format follows VEMCA: (event type, reporter location VLOC, timestamp) + sender id.
Honest vehicle within R_DET of an active real incident reports it every T_REP s (random phase),
with GPS noise sigma and a small misperception probability p_err.
A fraction rho of vehicles is malicious (chosen once per run):
  - wrong-type attack: near a real incident it reports the other event type;
  - phantom attack: it reports a non-existent event while within R_DET of a phantom location
    (phantoms are placed on the road network at random times; attackers near the same phantom
    collude by reporting the same fake event).
Labels: is_true = 1 only for honest, correctly-typed reports of a real incident.
gt = ground-truth group for clustering: f"R{inc}_t{type}" for reports at real incident inc with
claimed type, f"P{ph}_t{type}" for phantom reports.
"""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

BATCH_S = 30


def generate(fcd, inc, rho=0.2, n_phantom=None, r_det=100.0, t_rep=5.0, sigma=3.0, p_err=0.02,
             seed=0, ph_dur=(120, 300), mode="colluding"):
    rng = np.random.default_rng(seed)
    vehicles = fcd.id.unique()
    mal = set(rng.choice(vehicles, size=int(round(rho * len(vehicles))), replace=False)) if rho > 0 else set()
    phase = {v: rng.uniform(0, t_rep) for v in vehicles}
    # phantom events: random on-road positions sampled from vehicle positions, random windows
    n_phantom = len(inc) if n_phantom is None else n_phantom
    tmin, tmax = fcd.time.min() + 200, fcd.time.max() - ph_dur[1] - 30
    ph = []
    for j in range(n_phantom):
        t0 = rng.uniform(tmin, tmax)
        row = fcd[(fcd.time == np.round(t0))].sample(1, random_state=int(rng.integers(1e9)))
        ph.append(dict(ev=f"P{j+1}", x=row.x.iloc[0], y=row.y.iloc[0], t_start=round(t0),
                       t_end=round(t0 + rng.uniform(*ph_dur)), type=int(rng.integers(1, 3))))
    if mode == "independent":
        ph = []   # each attacker fabricates its own phantom (no coordination), handled below
    events = [dict(ev=f"R{int(r.inc_id)}", x=r.x, y=r.y, t_start=r.t_start, t_end=r.t_end, type=int(r.type), real=True)
              for r in inc.itertuples()] + [dict(e, real=False) for e in ph]
    out = []
    by_t = {t: g for t, g in fcd.groupby("time")}
    for e in events:
        for t in range(int(np.ceil(e["t_start"])), int(e["t_end"]) + 1):
            g = by_t.get(float(t))
            if g is None:
                continue
            d = np.hypot(g.x.values - e["x"], g.y.values - e["y"])
            for i in np.nonzero(d <= r_det)[0]:
                v = g.id.values[i]
                if ((t - phase[v]) % t_rep) >= 1.0:   # reports once every t_rep seconds
                    continue
                is_mal = v in mal
                if e["real"]:
                    if is_mal:
                        typ = 3 - e["type"]; true = 0                       # wrong-type attack
                    else:
                        typ = e["type"] if rng.random() > p_err else 3 - e["type"]
                        true = int(typ == e["type"])
                else:
                    if not is_mal:
                        continue                                            # honest cars ignore phantoms
                    typ = e["type"]; true = 0
                out.append((v, g.x.values[i] + rng.normal(0, sigma), g.y.values[i] + rng.normal(0, sigma),
                            float(t), typ, e["ev"], true, int(is_mal)))
    if mode == "independent":
        span = fcd.groupby("id").time.agg(["min", "max"])
        for j, v in enumerate(sorted(mal)):
            a, b = span.loc[v]
            if b - a < 60:
                continue
            t0 = rng.uniform(a, b - 60); typ = int(rng.integers(1, 3))
            g = fcd[(fcd.id == v) & (fcd.time >= t0) & (fcd.time <= t0 + 60)]
            for r in g.itertuples():
                if ((r.time - phase[v]) % t_rep) < 1.0:
                    out.append((v, r.x + rng.normal(0, sigma), r.y + rng.normal(0, sigma), float(r.time), typ,
                                f"P{j+1}", 0, 1))
    m = pd.DataFrame(out, columns=["sender", "x", "y", "t", "type", "event", "is_true", "malicious"])
    m["gt"] = m.event + "_t" + m.type.astype(str)
    m["batch"] = (m.t // BATCH_S).astype(int) + 1
    m = m.sort_values(["t", "sender"]).reset_index(drop=True)
    m.insert(0, "msg_id", np.arange(len(m)))
    return m, pd.DataFrame(events)
