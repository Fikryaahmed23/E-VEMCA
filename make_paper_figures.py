"""Make all data figures of the paper (PDF) in one common style.

Needs: data/delta_sweep.csv (stage 1), data_sumo/stage2_results.csv and data_sumo/stage2_sensitivity.csv (stage 2),
data_sumo/<scenario>/s<run>/incidents.csv and sumo/tahrir.net.xml (network figure).
Writes results/paper_figures/*.pdf with the file names used in the LaTeX source:
  fig_pg_ari_vs_delta.pdf (Fig. 3), fig_network.pdf (Fig. 4), fig_sensitivity.pdf (Fig. 6),
  fig_compare_methods.pdf (Fig. 7), fig_sumo_rule.pdf (Fig. 8).

Common style
  - every figure is drawn at its printed width (text width 5.15 in), so all text is 8 pt in the paper;
  - serif font matching the paper (Latin Modern / Computer Modern, else a fallback serif);
  - one colour per entity in every figure: E-VEMCA blue, VEMCA orange, ST-DBSCAN aqua, K-Means violet;
    the beacon rule (part of E-VEMCA) is blue and the majority rule (VEMCA's rule) orange;
  - accuracy, F1-score and false-event acceptance in %, ARI on its 0-1 scale;
  - spread between runs as a light band (mean +/- one standard deviation) behind the line;
  - panels labelled (a), (b), ...; light grid, no top/right frame, legends without frame.
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "paper_figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------------------------------------- style
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + \
         glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf"):
    font_manager.fontManager.addfont(f)                       # Latin Modern, if a TeX installation is present
TEXT_W = 5.15                                                 # \textwidth of the paper, inches
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300,
    })

METHOD = {"E-VEMCA": "#2a78d6", "VEMCA": "#eb6834", "ST-DBSCAN": "#1baf7a", "K-Means": "#6250d6"}
MARKER = {"E-VEMCA": "o", "VEMCA": "s", "ST-DBSCAN": "^", "K-Means": "D"}
RULE = {"beacon": ("Beacon validation", METHOD["E-VEMCA"], "o", "-"),
        "majority": ("Majority validation", METHOD["VEMCA"], "s", "--")}
METRIC = [("accuracy", "Accuracy", "#008300", "o", "-"), ("precision", "Precision", "#e87ba4", "s", "--"),
          ("recall", "Recall", "#eda100", "^", "-."), ("f1", "F1-score", "#e34948", "D", ":")]
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#104281"]            # one-hue ramp for an ordered parameter (delta)
MK = dict(mec="white", mew=0.5)


def save(fig, name):
    """Save a figure; on Windows a PDF that is open in a viewer cannot be overwritten."""
    path = os.path.join(OUT, name)
    try:
        fig.savefig(path)
    except PermissionError:
        print(f"  could not write {name}: it is probably open in a PDF viewer. Close it and run this file again.")
    plt.close(fig)


def band(ax, x, mean, std, color):
    """Spread between runs (mean +/- one standard deviation) as a light band behind the line."""
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0, zorder=1)


def end_label(ax, x, y, text, color, dy=0.0):
    """Direct label at the right end of a line."""
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color=INK,
                annotation_clip=False)


S1 = pd.read_csv(os.path.join(HERE, "data", "delta_sweep.csv"))
R = pd.read_csv(os.path.join(HERE, "data_sumo", "stage2_results.csv"))
SEN = pd.read_csv(os.path.join(HERE, "data_sumo", "stage2_sensitivity.csv"))

# ------------------------------------------------------------- Fig. 3: ARI against delta on the 2D VEMCA simulator
fig, ax = plt.subplots(figsize=(0.75 * TEXT_W, 2.3))
for m in ["E-VEMCA", "VEMCA"]:
    q = S1[S1.method == m].groupby("delta").ARI.agg(["mean", "std"])
    band(ax, q.index, q["mean"], q["std"], METHOD[m])
    ax.plot(q.index, q["mean"], color=METHOD[m], marker=MARKER[m], label=m, **MK)
ax.set_xlabel(r"Cluster boundary margin $\delta$ (px; 20 px $\approx$ one car length)")
ax.set_ylabel("ARI")
ax.set_ylim(0, 0.8)
ax.legend(loc="upper right")
save(fig, "fig_pg_ari_vs_delta.pdf")

# ------------------------------------------------------------- Fig. 4: El-Tahrir network with the incidents of the test runs
try:
    import sumolib
    net = sumolib.net.readNet(os.path.join(HERE, "sumo", "tahrir.net.xml"))
    fig, ax = plt.subplots(figsize=(TEXT_W, 3.3))
    X, Y = [], []
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        xs, ys = zip(*e.getShape())
        X += xs
        Y += ys
        n = e.getLaneNumber()
        ax.plot(xs, ys, color="#52514e" if n >= 2 else "#c3c2b7", lw=0.5 + 0.45 * n, solid_capstyle="round", zorder=1)
    inc = pd.concat([pd.read_csv(os.path.join(HERE, "data_sumo", sc, f"s{s}", "incidents.csv"))
                     for sc in ["congested", "free-flow"] for s in range(3, 8)])
    for t, c, mk, lab in [(1, "#e34948", "X", "Incident: accident (vehicle stopped)"),
                          (2, "#eda100", "^", "Incident: hazard (lane limited to 2 m/s)")]:
        d = inc[inc.type == t]
        ax.scatter(d.x, d.y, s=16, c=c, marker=mk, edgecolors="white", linewidths=0.4, zorder=4, label=lab)
    ax.plot([], [], color="#52514e", lw=1.4, label=r"Road with $\geq$ 2 lanes per direction")
    ax.plot([], [], color="#c3c2b7", lw=0.95, label="Single-lane road")
    x0, y0, x1, y1 = min(X), min(Y), max(X), max(Y)
    ax.set_xlim(x0 - 30, x1 + 30)
    ax.set_ylim(y0 - 60, y1 + 30)
    ax.plot([x1 - 200, x1], [y0 - 30, y0 - 30], color=INK, lw=1.2)
    ax.text(x1 - 100, y0 - 18, "200 m", ha="center", fontsize=7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(0.98, 1.0))
    save(fig, "fig_network.pdf")
except ImportError:
    print("  sumolib not installed: the network figure (fig_network.pdf) was skipped")

# ------------------------------------------------------------- Fig. 6: sensitivity of E-VEMCA (congested, 20% colluding, beacon)
fig, axs = plt.subplots(1, 2, figsize=(TEXT_W, 2.3))
A = SEN[(SEN.sweep == "delta_t") & (SEN.delta_t <= 30)]   # delta_t above the 30 s batch length has no effect by construction
for d, c in zip(sorted(A.delta.unique()), RAMP):
    g = 100 * A[A.delta == d].groupby("delta_t").f1.mean()
    axs[0].plot(g.index, g.values, color=c, marker="o", label=rf"$\delta$ = {int(d)} m", **MK)
axs[0].set_xlabel(r"Temporal threshold $\delta_t$ (s)")
axs[0].set_ylabel("F1-score (%)")
axs[0].set_ylim(80, 92)
axs[0].legend(loc="lower right")
axs[0].set_title(r"(a) F1-score against $\delta_t$")
q = 100 * SEN[SEN.sweep == "delta"].groupby("delta")[[m[0] for m in METRIC]].mean()
for k, lab, c, mk, ls in METRIC:
    axs[1].plot(q.index, q[k], color=c, marker=mk, ls=ls, label=lab, **MK)
axs[1].set_xlabel(r"Cluster boundary margin $\delta$ (m)")
axs[1].set_ylabel("Metric (%)")
axs[1].set_ylim(60, 100)
axs[1].legend(ncol=2, loc="lower right")
axs[1].set_title(r"(b) All metrics against $\delta$ ($\delta_t$ = 10 s)")
fig.tight_layout(w_pad=1.5)
save(fig, "fig_sensitivity.pdf")

# ------------------------------------------------------------- Fig. 7: the four clustering methods with the beacon validation
meths = ["VEMCA", "K-Means", "ST-DBSCAN", "E-VEMCA"]
fig, axs = plt.subplots(1, 4, figsize=(TEXT_W, 2.3), sharey=True)
for ax, (k, title) in zip(axs, [("accuracy", "(a) Accuracy"), ("precision", "(b) Precision"),
                                ("recall", "(c) Recall"), ("f1", "(d) F1-score")]):
    x = np.arange(len(meths))
    for i, sc in enumerate(["congested", "free-flow"]):
        d = R[(R.scenario == sc) & (R.rho == 0.2) & (R.attack == "colluding") & (R.validation == "beacon")]
        ys = [100 * d[d.method == m][k].mean() for m in meths]
        ax.bar(x + (i - 0.5) * 0.4, ys, 0.38, color=[METHOD[m] for m in meths], alpha=1 if i == 0 else 0.45,
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, meths, rotation=40, ha="right")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Value (%)")
fig.legend(handles=[Patch(color=MUTED, label="Congested (dark)"), Patch(color=MUTED, alpha=0.45, label="Free-flow (light)")],
           ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(w_pad=0.6)
save(fig, "fig_compare_methods.pdf")

# ------------------------------------------------------------- Fig. 8: E-VEMCA with majority vs beacon validation against rho
fig, axs = plt.subplots(2, 2, figsize=(TEXT_W, 3.6), sharex=True)
for j, (sc, title) in enumerate([("congested", "Congested"), ("free-flow", "Free-flow")]):
    d = R[(R.scenario == sc) & (R.method == "E-VEMCA") & ((R.attack == "colluding") | (R.rho == 0))]
    for i, (k, ylab) in enumerate([("f1", "F1-score (%)"), ("false_event_acceptance", "False events accepted (%)")]):
        ax = axs[i, j]
        for v in ["majority", "beacon"]:
            lab, c, mk, ls = RULE[v]
            q = 100 * d[d.validation == v].groupby("rho")[k].agg(["mean", "std"])
            band(ax, 100 * q.index, q["mean"], q["std"], c)
            ax.plot(100 * q.index, q["mean"], color=c, marker=mk, ls=ls, label=lab, **MK)
        ax.set_ylim(-3, 105)
        ax.set_title(f"({'abcd'[2 * i + j]}) {title}")
        if i == 1:
            ax.set_xlabel("Malicious vehicles (%)")
        if j == 0:
            ax.set_ylabel(ylab)
axs[0, 0].legend(loc="lower left")
fig.tight_layout(h_pad=0.8, w_pad=1.5)
save(fig, "fig_sumo_rule.pdf")

print("Paper figures:", OUT)
