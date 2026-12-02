"""STAGE 1 - STEP 4: put all Stage 1 results in one Excel file and draw the figures. Needs the outputs of step 3.

Writes in results/:
  stage1_results.xlsx       sheets: Summary, Per run, E-VEMCA vs VEMCA, Delta sweep, Tuning, Data, Settings
  fig_ari_by_method.png     ARI of VEMCA and E-VEMCA (mean and std over test runs 4-10)
  fig_ari_vs_delta.png      ARI of VEMCA and E-VEMCA for increasing delta
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl.styles import Alignment, Font

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
ORDER = ["VEMCA", "E-VEMCA"]
COL = {"VEMCA": "#eb6834", "E-VEMCA": "#2a78d6"}

R = pd.read_csv(os.path.join(DATA, "results.csv"))
T = pd.read_csv(os.path.join(DATA, "tuning.csv"))
D = pd.read_csv(os.path.join(DATA, "delta_sweep.csv"))

# ---- Summary (test runs 4-10)
g = R.groupby("method")
summ = pd.DataFrame({
    "Tuned parameters": g.params.first(),
    "ARI mean": g.ARI.mean(), "ARI std": g.ARI.std(),
    "NMI mean": g.NMI.mean(), "Pair F1 mean": g.pair_f1.mean(),
    "Pair precision mean": g.pair_precision.mean(), "Pair recall mean": g.pair_recall.mean(),
    "Clusters found (mean)": g.k_pred.mean(), "True clusters (mean)": g.k_true.mean(),
}).loc[ORDER].round(3)
summ.index.name = "Method"

# ---- ARI per test run, and E-VEMCA against each method
per = R.pivot(index="run", columns="method", values="ARI")[ORDER].round(3)
per.index.name = "Test run"
from scipy.stats import wilcoxon
dd = D.pivot_table(index=["run", "delta"], columns="method", values="ARI")
vs = pd.DataFrame({"Comparison": ["Tuned parameters (test runs 4-10)", "Same delta, all delta values (8 deltas x 7 runs)"],
                   "E-VEMCA better in": [f"{int((per['E-VEMCA'] > per['VEMCA']).sum())} of {len(per)}",
                                         f"{int((dd['E-VEMCA'] > dd['VEMCA']).sum())} of {len(dd)}"],
                   "Mean ARI difference (E-VEMCA minus VEMCA)": [round((per["E-VEMCA"] - per["VEMCA"]).mean(), 3),
                                                                 round((dd["E-VEMCA"] - dd["VEMCA"]).mean(), 3)],
                   "Wilcoxon p": [round(wilcoxon(per["E-VEMCA"], per["VEMCA"]).pvalue, 4),
                                  round(wilcoxon(dd["E-VEMCA"], dd["VEMCA"]).pvalue, 4)]})

# ---- Delta sweep
dsw = D.groupby(["method", "delta"]).ARI.agg(["mean", "std"]).round(3).reset_index()
dsw.columns = ["Method", "delta", "ARI mean", "ARI std"]

# ---- Data overview
rows = []
for s in range(1, 11):
    p = os.path.join(DATA, f"s{s}", "reports.csv")
    if not os.path.exists(p):
        continue
    r = pd.read_csv(p)
    rd = r.drop_duplicates(["sender", "x", "y", "t", "type"])
    a = pd.read_csv(os.path.join(DATA, f"s{s}", "accidents.csv"))
    rows.append({"Run": s, "Used for": "tuning" if s <= 3 else "test", "Raw messages": len(r),
                 "Messages after removing duplicates": len(rd), "Accident messages": int((rd.type == 1).sum()),
                 "Stop messages": int((rd.type == 2).sum()), "Accidents": len(a),
                 "Vehicles reporting": rd.sender.nunique(),
                 "Ground-truth clusters": (rd.batch.astype(str) + rd.cause + rd.type.astype(str)).nunique()})
data = pd.DataFrame(rows)

settings = pd.DataFrame({"Setting": [
    "Simulator", "Run length", "Runs", "Accidents per run", "Accident duration", "Batch length", "Duplicates",
    "Street rule", "Ground truth", "Tuning", "Metrics"], "Value": [
    "Original VEMCA simulator (Pygame, github.com/sihyunglee26/Clustering-Simulation), simulated clock",
    "600 s", "10 (runs 1-3 tuning, 4-10 test)", "8", "30-90 s", "30 s",
    "Exact duplicate messages removed (as in VEMCA)",
    "Both methods: messages on different streets never share a cluster (VEMCA paper, Sec. IV-A)",
    "Real cause of each message (accident, or head of its queue), per batch and type",
    "Grid search, best mean ARI on runs 1-3; parameters then fixed for runs 4-10",
    "Adjusted Rand index (ARI); NMI; pair-counting precision, recall and F1"]})

xlsx = os.path.join(OUT, "stage1_results.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    summ.to_excel(w, sheet_name="Summary")
    per.to_excel(w, sheet_name="Per run")
    vs.to_excel(w, sheet_name="E-VEMCA vs VEMCA", index=False)
    dsw.to_excel(w, sheet_name="Delta sweep", index=False)
    T.to_excel(w, sheet_name="Tuning", index=False)
    data.to_excel(w, sheet_name="Data", index=False)
    settings.to_excel(w, sheet_name="Settings", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2"
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
print("Excel:", xlsx)

# ---- Figures
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(3.2, 3))
x = np.arange(len(ORDER))
ax.bar(x, summ["ARI mean"], yerr=summ["ARI std"], color=[COL[m] for m in ORDER], capsize=3, width=0.6)
for i, m in enumerate(ORDER):
    ax.text(i, summ.loc[m, "ARI mean"] + summ.loc[m, "ARI std"] + 0.015, f"{summ.loc[m, 'ARI mean']:.2f}",
            ha="center", fontsize=8)
ax.set_xticks(x, ORDER)
ax.set_ylabel("ARI (test runs 4-10)")
ax.set_ylim(0, 0.8)
fig.savefig(os.path.join(OUT, "fig_ari_by_method.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3))
for m, mk in [("VEMCA", "s"), ("E-VEMCA", "o")]:
    q = dsw[dsw.Method == m]
    ax.plot(q.delta, q["ARI mean"], marker=mk, color=COL[m], label=m, lw=2, ms=5)
    ax.fill_between(q.delta, q["ARI mean"] - q["ARI std"], q["ARI mean"] + q["ARI std"], color=COL[m], alpha=0.12, lw=0)
ax.set_xlabel("Cluster boundary margin δ (px; 20 px = one car length)")
ax.set_ylabel("ARI (test runs 4-10)")
ax.set_ylim(0, 0.8)
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "fig_ari_vs_delta.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Figures:", OUT)
print(summ[["ARI mean", "ARI std"]].to_string())
