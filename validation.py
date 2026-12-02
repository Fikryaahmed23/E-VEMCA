"""Stage 2 (SUMO): validation rules and metrics.

Validation rules, applied to the clusters of each 30 s batch:
  majority : a cluster is accepted if at least m_min different vehicles report it
             (the claim of a cluster = its most frequent event type);
  beacon   : majority rule, plus the beacon test. The observers of a cluster are the vehicles whose beacons
             (position broadcast every second by every vehicle) stayed within r_obs of the cluster centre for at
             least t_dw seconds while the cluster was active. The cluster is accepted only if
             reporters / (reporters + silent observers) >= tau.
In both rules, if two accepted clusters closer than r_conf claim different types, only the one with more reporters
is kept. A message is accepted if its cluster is accepted and it reports the cluster's claim.
"""
import math
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

R_CONF = 100.0   # conflict radius (m)


def validate(d, lab, beacons, rule, m_min, tau=0.5, r_obs=100.0, t_dw=5):
    g = pd.DataFrame({"lab": lab, "type": d.type.values, "sender": d.sender.values,
                      "x": d.x.values, "y": d.y.values, "t": d.t.values})
    st = g.groupby("lab").agg(claim=("type", lambda s: s.value_counts().idxmax()), sup=("sender", "nunique"),
                              cx=("x", "mean"), cy=("y", "mean"), t0=("t", "min"), t1=("t", "max"))
    acc = st.sup >= m_min
    if rule == "beacon":
        senders = g.groupby("lab").sender.agg(set)
        for k in st.index[acc]:
            w = beacons[(beacons.time >= st.t0[k]) & (beacons.time <= st.t1[k])]
            near = w.id.values[np.hypot(w.x.values - st.cx[k], w.y.values - st.cy[k]) <= r_obs]
            u, cnt = np.unique(near, return_counts=True)
            everyone = set(u[cnt >= t_dw]) | senders[k]
            if len(senders[k]) / max(len(everyone), 1) < tau:
                acc[k] = False
    ids = st.index[acc].tolist()
    for a in ids:
        for b in ids:
            if a < b and acc[a] and acc[b] and st.claim[a] != st.claim[b] and \
                    math.hypot(st.cx[a] - st.cx[b], st.cy[a] - st.cy[b]) <= R_CONF:
                if st.sup[a] >= st.sup[b]:
                    acc[b] = False
                else:
                    acc[a] = False
    return (acc.reindex(g.lab).values & (g.type.values == st.claim.reindex(g.lab).values)).astype(int)


def cluster_batches(m, fn, params):
    """Cluster each 30 s batch separately; returns {batch: (messages sorted by time, labels)}."""
    out = {}
    for k, d in m.groupby("batch", sort=True):
        d = d.sort_values("t")
        out[k] = (d, np.asarray(fn(d, *params)))
    return out


def labels_of(m, clusters):
    labs = np.empty(len(m), object)
    for k, (d, lab) in clusters.items():
        labs[d.index] = [f"{k}_{x}" for x in lab]
    return labs.astype(str)


def validate_all(m, fcd, clusters, rule, vparams):
    acc = np.zeros(len(m), int)
    for k, (d, lab) in clusters.items():
        bc = fcd[(fcd.time >= d.t.min()) & (fcd.time <= d.t.max())] if rule == "beacon" else None
        acc[d.index] = validate(d, lab, bc, rule, *vparams)
    return labels_of(m, clusters), acc


def true_groups(m):
    return (m["gt"] + "_b" + m.batch.astype(str)).values


def metrics(m, labs, accept):
    """Message level: accuracy, precision, recall, F1, FPR of accepting true messages.
    Event level: a real incident is detected if >= 50% of its true messages are accepted;
    a false (phantom) event is accepted if any of its messages is accepted. ARI of the clustering."""
    y, p = m.is_true.values, accept
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    ev = m.assign(acc=accept)
    real = ev[ev.event.str.startswith("R") & (ev.is_true == 1)].groupby("event").acc.mean()
    ph = ev[ev.event.str.startswith("P")].groupby("event").acc.max()
    return dict(accuracy=(tp + tn) / len(y), precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                fpr=fp / (fp + tn) if fp + tn else 0.0,
                event_detection=float((real >= 0.5).mean()) if len(real) else np.nan,
                false_event_acceptance=float(ph.mean()) if len(ph) else 0.0,
                ARI=adjusted_rand_score(true_groups(m), labs), messages=len(m), false_messages=int((y == 0).sum()))
