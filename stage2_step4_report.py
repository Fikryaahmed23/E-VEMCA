"""STAGE 2 - STEP 4: put all SUMO results in one Excel file and draw the figures. Needs stage2_step3_evaluate.py.

Writes in results/:
  stage2_results.xlsx   sheets: Main <scenario> (rho = 0.2, colluding), No attack, Robustness, Statistics,
                        Tuned parameters, Settings, All runs
  fig2_main_<scenario>.png          F1, accuracy, false-event acceptance of the 8 pipelines (rho = 0.2, colluding)
  fig2_f1_vs_rho_<scenario>.png     F1 against the share of attackers (both attack modes)
  fig2_fea_vs_rho_<scenario>.png    false-event acceptance against the share of attackers (both attack modes)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from openpyxl.styles import Alignment, Font

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_sumo")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
ORDER = ["VEMCA", "K-Means", "ST-DBSCAN", "E-VEMCA"]
COL = {"VEMCA": "#eb6834", "K-Means": "#a3a29d", "ST-DBSCAN": "#1baf7a", "E-VEMCA": "#2a78d6"}
MET = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "fpr": "FPR",
       "event_detection": "Event detection", "false_event_acceptance": "False-event acceptance", "ARI": "ARI"}
SCN = ["congested", "free-flow"]
REF = "E-VEMCA + beacon"

R = pd.read_csv(os.path.join(DATA, "stage2_results.csv"))
R["pipeline"] = R.method + " + " + R.validation
PIPES = [f"{m} + {v}" for v in ["majority", "beacon"] for m in ORDER]


def table(q):
    g = q.groupby("pipeline")[list(MET)]
    t = (100 * g.mean()).round(1).astype(str) + " ± " + (100 * g.std()).round(1).astype(str)
    t = t.reindex(PIPES).rename(columns=MET)
    t.index.name = "Clustering + validation (%)"
    return t


sheets = {}
for sc in SCN:
    sheets[f"Main {sc}"] = table(R[(R.scenario == sc) & (R.rho == 0.2) & (R.attack == "colluding")])
na = R[R.rho == 0]
sheets["No attack"] = (100 * na.groupby(["scenario", "pipeline"])[list(MET)].mean()).round(1).rename(columns=MET)
sheets["Robustness"] = (100 * R.groupby(["scenario", "attack", "rho", "pipeline"])[
    ["accuracy", "f1", "fpr", "false_event_acceptance", "event_detection"]].mean()).round(1).rename(columns=MET)

rows = []                     # E-VEMCA + beacon against every other pipeline, paired over runs, rho > 0, both modes
for sc in SCN:
    P = R[(R.scenario == sc) & (R.rho > 0)].pivot_table(index=["run", "rho", "attack"], columns="pipeline",
                                                         values=["f1", "false_event_acceptance"])
    for p in PIPES:
        if p == REF:
            continue
        r = {"Scenario": sc, "Compared with": p}
        for k, lab, better in [("f1", "F1", 1), ("false_event_acceptance", "False-event acceptance", -1)]:
            a, b = P[(k, REF)], P[(k, p)]
            d = a - b
            r[f"{lab}: mean difference (points)"] = round(100 * d.mean(), 1)
            r[f"{lab}: E-VEMCA + beacon better / equal / worse"] = \
                f"{int((better * d > 0).sum())} / {int((d == 0).sum())} / {int((better * d < 0).sum())}"
            r[f"{lab}: Wilcoxon p"] = round(wilcoxon(a, b).pvalue, 4) if (d != 0).any() else 1.0
        rows.append(r)
sheets["Statistics"] = pd.DataFrame(rows).set_index(["Scenario", "Compared with"])

tp = R.groupby(["scenario", "method", "validation"])[["cparams", "vparams"]].first()
tp.columns = ["Clustering parameters", "Validation parameters"]
sheets["Tuned parameters"] = tp
sheets["Settings"] = pd.DataFrame({"Setting": [
    "Network", "Scenarios", "Run length", "Incidents", "Runs", "Reporting", "Attackers", "Batches", "Street rule",
    "Clustering parameters", "Validation parameters", "VEMCA", "E-VEMCA", "K-Means", "ST-DBSCAN",
    "Majority rule", "Beacon rule"], "Value": [
    "El-Tahrir, Cairo (OpenStreetMap), SUMO 1.28 with TraCI",
    "congested: one new vehicle every 2.2 s; free-flow: every 3.0 s",
    "3,600 s", "12 per run (accidents and hazards, 90-240 s)", "runs 1-2 tuning, runs 3-7 test",
    "every vehicle within 100 m of an active incident reports it every 5 s; GPS noise 3 m; 2% wrong type",
    "share rho of all vehicles; wrong type at real incidents + false events (colluding or independent)",
    "30 s",
    "not used: the network has no street names and vehicles on crossing streets also see an incident",
    "best mean ARI on runs 1-2 (rho = 0.2, colluding)", "best mean F1 on runs 1-2, per rule",
    "(delta m)", "(delta m, delta_t s, B_max m)", "k chosen by silhouette", "(eps1 m, eps2 s, minPts)",
    "(m_min)", "(m_min, tau, r_obs m, t_dw s)"]}).set_index("Setting")
sheets["All runs"] = R.drop(columns="pipeline").round(4)

xlsx = os.path.join(OUT, "stage2_results.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name, index=name != "All runs")
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2"
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
print("Excel:", xlsx)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
for sc in SCN:
    q = R[(R.scenario == sc) & (R.rho == 0.2) & (R.attack == "colluding")]
    keys = ["f1", "accuracy", "false_event_acceptance"]
    mu, sd = 100 * q.groupby("pipeline")[keys].mean(), 100 * q.groupby("pipeline")[keys].std()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, k, title in zip(axs, keys, ["F1 (higher is better)", "Accuracy (higher is better)",
                                        "False-event acceptance (lower is better)"]):
        for j, v in enumerate(["majority", "beacon"]):
            for i, m in enumerate(ORDER):
                p, x = f"{m} + {v}", j * 5 + i
                ax.bar(x, mu.loc[p, k], yerr=sd.loc[p, k], color=COL[m], width=0.85, capsize=2,
                       label=m if (j == 0 and k == "f1") else None)
                ax.text(x, mu.loc[p, k] + sd.loc[p, k] + 1.5, f"{mu.loc[p, k]:.0f}", ha="center", fontsize=7)
        ax.set_xticks([1.5, 6.5], ["Majority rule", "Beacon rule"])
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 112)
    axs[0].set_ylabel(f"% ({sc}, rho = 0.2, colluding)")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.savefig(os.path.join(OUT, f"fig2_main_{sc}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    for k, tag, ylab in [("f1", "f1", "F1 (%)"), ("false_event_acceptance", "fea", "False-event acceptance (%)")]:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for ax, mode in zip(axs, ["colluding", "independent"]):
            d = R[(R.scenario == sc) & ((R.attack == mode) | (R.rho == 0))]
            mm = 100 * d.groupby(["method", "validation", "rho"])[k].mean()
            for m in ORDER:
                for v, ls in [("beacon", "-"), ("majority", "--")]:
                    y = mm.loc[(m, v)]
                    ax.plot(y.index, y.values, ls, marker="o" if v == "beacon" else None, ms=4, color=COL[m],
                            lw=1.8, label=f"{m} + {v}")
            ax.set_title(f"{sc}, {mode} attackers", fontsize=9)
            ax.set_xlabel("Share of malicious vehicles rho")
            ax.set_ylim(0, 105)
        axs[0].set_ylabel(ylab)
        axs[1].legend(frameon=False, fontsize=7, ncol=2)
        fig.savefig(os.path.join(OUT, f"fig2_{tag}_vs_rho_{sc}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
print("Figures:", OUT)
for sc in SCN:
    q = R[(R.scenario == sc) & (R.rho == 0.2) & (R.attack == "colluding")]
    print(f"\n{sc}, rho = 0.2, colluding (%)")
    print((100 * q.groupby("pipeline")[["accuracy", "f1", "false_event_acceptance", "event_detection", "ARI"]]
           .mean()).round(1).reindex(PIPES).to_string())
