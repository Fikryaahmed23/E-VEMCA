"""The clustering methods.

  vemca(df, delta)                      VEMCA as described in its paper (Khatri et al., IEEE Access 2023)
  evemca(df, delta, delta_t, b_max)     E-VEMCA (our method)
  kmeans(df)                            K-Means, number of clusters chosen by the silhouette score  (Stage 2)
  stdbscan(df, eps1, eps2, min_samples) ST-DBSCAN (Birant & Kut 2007)                              (Stage 2)

Each function receives the messages of one 30 s batch, sorted by time, and returns one cluster label per message.

Same-street rule (VEMCA paper, Sec. IV-A): if the messages have a column 'road', two messages on different
streets never belong to the same cluster; an intersection, written 'A|B', belongs to both streets A and B.
Stage 1 (VEMCA simulator) uses this rule. Stage 2 (SUMO) does not: the SUMO network has no street names,
and vehicles on crossing streets also see an incident, so there the messages have no 'road' column.
"""
import math
import warnings
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _roads(df):
    return df.road.values if "road" in df.columns else np.full(len(df), "all", dtype=object)


def same_street(a, b):
    """True if the two messages are on the same street (an intersection belongs to both of its streets)."""
    return a == b or bool(set(a.split("|")) & set(b.split("|")))


# ---------------------------------------------------------------------------------------------------- VEMCA
def vemca(df, delta):
    """VEMCA as described in its paper.
    Distance = Euclidean distance over (x, y, time, event ID). A message joins the nearest cluster on the same
    street whose boundary contains it; otherwise it starts a new cluster with boundary delta.
    Centroid = running mean; boundary = largest member distance + delta.
    Two clusters on the same street merge while the distance of their centroids <= sum of their boundaries."""
    P = df[["x", "y", "t", "type"]].values.astype(float)
    R = _roads(df)
    cl = []
    for i in range(len(df)):
        best, bd = None, math.inf
        for c in cl:
            if not same_street(c["road"], R[i]):
                continue
            d = float(np.linalg.norm(P[i] - c["m"]))
            if d <= c["B"] and d < bd:
                best, bd = c, d
        if best is None:
            cl.append(dict(m=P[i].copy(), B=delta, road=R[i], idx=[i]))
        else:
            c = best
            c["idx"].append(i)
            c["m"] = c["m"] + (P[i] - c["m"]) / len(c["idx"])
            c["B"] = float(np.linalg.norm(P[c["idx"]] - c["m"], axis=1).max()) + delta
    merged = True
    while merged:
        merged = False
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                A, Bc = cl[a], cl[b]
                if same_street(A["road"], Bc["road"]) and np.linalg.norm(A["m"] - Bc["m"]) <= A["B"] + Bc["B"]:
                    A["idx"] += Bc["idx"]
                    A["m"] = P[A["idx"]].mean(0)
                    A["B"] = float(np.linalg.norm(P[A["idx"]] - A["m"], axis=1).max()) + delta
                    cl.pop(b)
                    merged = True
                    break
            if merged:
                break
    return _labels(len(df), [c["idx"] for c in cl])


# -------------------------------------------------------------------------------------------------- E-VEMCA
def evemca(df, delta, delta_t, b_max):
    """E-VEMCA. Separate thresholds for space (delta, in px or m) and time (delta_t, in s) instead of one
    mixed distance. A message joins the NEAREST cluster that has the same event type, is on the same street,
    contains it within its boundary, and whose latest message is at most delta_t seconds older (sliding window).
    Boundary = largest member distance + delta, capped at b_max.
    Two clusters merge if same type, same street, boundaries intersect and the time gap between them <= delta_t."""
    X, Y, T, E, R = df.x.values, df.y.values, df.t.values, df.type.values, _roads(df)
    cl = []
    for i in range(len(df)):
        best, bd = None, math.inf
        for c in cl:
            if c["ev"] != E[i] or T[i] - c["tl"] > delta_t or not same_street(c["road"], R[i]):
                continue
            d = math.hypot(X[i] - c["cx"], Y[i] - c["cy"])
            if d <= c["B"] and d < bd:
                best, bd = c, d
        if best is None:
            cl.append(dict(ev=E[i], road=R[i], cx=X[i], cy=Y[i], t0=T[i], tl=T[i], B=delta, idx=[i]))
        else:
            c = best
            c["idx"].append(i)
            n = len(c["idx"])
            c["cx"] += (X[i] - c["cx"]) / n
            c["cy"] += (Y[i] - c["cy"]) / n
            c["tl"] = max(c["tl"], T[i])
            m = np.array(c["idx"])
            c["B"] = min(np.hypot(X[m] - c["cx"], Y[m] - c["cy"]).max() + delta, b_max)
    merged = True
    while merged:
        merged = False
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                A, Bc = cl[a], cl[b]
                gap = max(A["t0"], Bc["t0"]) - min(A["tl"], Bc["tl"])
                if (A["ev"] == Bc["ev"] and gap <= delta_t and same_street(A["road"], Bc["road"])
                        and math.hypot(A["cx"] - Bc["cx"], A["cy"] - Bc["cy"]) <= A["B"] + Bc["B"]):
                    A["idx"] += Bc["idx"]
                    m = np.array(A["idx"])
                    A["cx"], A["cy"] = X[m].mean(), Y[m].mean()
                    A["t0"], A["tl"] = min(A["t0"], Bc["t0"]), max(A["tl"], Bc["tl"])
                    A["B"] = min(np.hypot(X[m] - A["cx"], Y[m] - A["cy"]).max() + delta, b_max)
                    cl.pop(b)
                    merged = True
                    break
            if merged:
                break
    return _labels(len(df), [c["idx"] for c in cl])


# -------------------------------------------------------------------------------------------------- K-Means
def kmeans(df, k_max=15):
    """K-Means on standardised (x, y, time, type), separately on each street if the rule applies.
    The number of clusters k (2 ... k_max) is chosen by the best silhouette score."""
    def fit(d):
        n = len(d)
        if n < 3:
            return np.zeros(n, int)
        F = d[["x", "y", "t", "type"]].values.astype(float)
        F = (F - F.mean(0)) / np.where(F.std(0) > 0, F.std(0), 1)
        best, lab = -2, np.zeros(n, int)
        for k in range(2, min(k_max, n - 1) + 1):
            l = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(F)
            if len(set(l)) > 1:
                s = silhouette_score(F, l)
                if s > best:
                    best, lab = s, l
        return lab

    lab = np.zeros(len(df), int)
    off = 0
    for _, idx in df.assign(_r=_roads(df)).groupby("_r").indices.items():
        l = fit(df.iloc[idx])
        lab[idx] = l + off
        off += int(l.max()) + 1
    return lab


# ------------------------------------------------------------------------------------------------ ST-DBSCAN
def stdbscan(df, eps1, eps2, min_samples):
    """ST-DBSCAN: two messages are neighbours if spatial distance <= eps1, time difference <= eps2,
    same event type (and same street if the rule applies). Clusters are then formed as in DBSCAN;
    noise messages become single-message clusters."""
    X, Y, T, E, R = df.x.values, df.y.values, df.t.values, df.type.values, _roads(df)
    u = list(dict.fromkeys(R))
    ok = {(p, q): same_street(p, q) for p in u for q in u}
    street = np.array([[ok[(p, q)] for q in R] for p in R])
    nb = ((np.hypot(X[:, None] - X[None], Y[:, None] - Y[None]) <= eps1)
          & (np.abs(T[:, None] - T[None]) <= eps2) & (E[:, None] == E[None]) & street)
    lab = DBSCAN(eps=1.0, min_samples=min_samples, metric="precomputed").fit(np.where(nb, 0.0, 2.0)).labels_
    nxt = lab.max() + 1
    for i in np.where(lab < 0)[0]:
        lab[i] = nxt
        nxt += 1
    return lab


def _labels(n, groups):
    lab = np.empty(n, int)
    for k, g in enumerate(groups):
        lab[g] = k
    return lab
