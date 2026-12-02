# E-VEMCA — reproduction package

Code and data generators for the paper *Robust Real-Time Event Message Validation in VANETs using Adaptive Clustering and Realistic Traffic Simulation* (F. A. Seddik, S. S. Mohammed, H. A. Tageldien, R. M. Zaki; revised version submitted to *Wireless Networks*, Springer).

This repository reproduces every experiment, table and data figure of the paper. Each experiment is split into small step files that you can run one by one, for example in VS Code.

- **Stage 1 (2D VEMCA simulator, Section 4.3 of the paper).** VEMCA, implemented as described in its paper (Khatri et al., IEEE Access 2023), against E-VEMCA, our improved version. Both receive exactly the same messages.
- **Stage 2 (SUMO, El-Tahrir network, Cairo; Sections 4.4–4.7).** VEMCA, E-VEMCA, K-Means and ST-DBSCAN, each combined with two validation rules: majority and beacon. Tested without attackers and with attackers.

## Setup (once)

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

This command also installs SUMO 1.28 (the `eclipse-sumo` package). A separate SUMO installation is not needed.

## Stage 1: VEMCA vs E-VEMCA on the 2D VEMCA simulator

Open the folder in VS Code. Open each file and press **Run Python File**, in this order:

| Step | File | What it does | Time |
|---|---|---|---|
| 1 | `stage1_step1_watch_simulation.py` | Shows one simulation run in a window: cars, traffic lights, and accidents as red circles. Optional. | as long as you watch |
| 2 | `stage1_step2_simulate_all.py` | Makes the 10 runs without a window and saves every message together with its real cause. | ~1 min |
| 3 | `stage1_step3_evaluate.py` | Tunes each method on runs 1–3, tests it on runs 4–10, and sweeps δ. | ~1 min |
| 4 | `stage1_step4_report.py` | Writes `results/stage1_results.xlsx` and two figures. | seconds |

`run_stage1.py` runs steps 2–4 in one go.

### Stage 1 rules

- Both methods use the **same-street rule** of the VEMCA paper. Two messages on different streets never share a cluster, and an intersection belongs to both of its streets.
- Messages are grouped in 30 s batches.
- Exact duplicate messages are removed first.

### Expected results (test runs 4–10)

| Method | Tuned parameters | ARI (mean ± std) |
|---|---|---|
| VEMCA | δ = 5 | 0.395 ± 0.166 |
| E-VEMCA | δ = 10, δt = 20 s, B_max = 100 | 0.450 ± 0.099 |

The δ sweep runs 8 values of δ on each of the 7 test runs, with the same δ for both methods. E-VEMCA has a higher ARI in **56 of 56** cases, with a mean difference of +0.12. With the parameters tuned on runs 1–3, the difference (0.45 against 0.40) is not significant over seven runs (Wilcoxon p = 0.30).

## Stage 2: SUMO, with attackers and validation

| Step | File | What it does | Time |
|---|---|---|---|
| 1 | `stage2_step1_watch_sumo.py` | Opens the SUMO window (sumo-gui) and shows one run. Optional. | as long as you watch |
| 2 | `stage2_step2_simulate_all.py` | Makes 7 runs for each of the two traffic scenarios. Each run lasts 3,600 s and contains 12 incidents. | ~15 min |
| 3 | `stage2_step3_evaluate.py` | For every run, it generates the messages and the attackers, then clusters and validates them with every method. It tunes on runs 1–2 and tests on runs 3–7. It uses several CPU cores. | ~30–60 min |
| 4 | `stage2_step4_report.py` | Writes `results/stage2_results.xlsx` and six figures. | seconds |
| 5 | `stage2_step5_sensitivity.py` | Sensitivity of E-VEMCA to δt and δ (congested traffic, 20% colluding attackers). | ~5 min |
| 6 | `stage2_step6_timing.py` | Processing time per message: E-VEMCA clustering, E-VEMCA clustering + validation, and ST-DBSCAN clustering. | ~1 min |
| 7 | `stage2_step7_same_validation.py` | Optional check: beacon validation with identical parameters for all methods. | ~40 min |
| 8 | `stage2_step8_message_classes.py` | Message classes of the test runs (Table 4 of the paper). | ~1 min |
| – | `make_paper_figures.py` | Draws the data figures of the paper (PDF), all in one common style, from the results of both stages into `results/paper_figures/`. | seconds |

`run_stage2.py` runs steps 2–6, step 8 and `make_paper_figures.py` in one go.

### Stage 2 setup

- **Scenarios.** Congested: one new vehicle every 2.2 s. Free-flow: one new vehicle every 3.0 s.
- **Incidents.** Accidents and hazards are injected through TraCI. They last 90–240 s.
- **Messages.**
  - Every vehicle within 100 m of an active incident reports it every 5 s.
  - GPS noise is σ = 3 m.
  - Each message has a 2% chance of carrying the wrong event type.
- **Attackers.** A share ρ (0 to 0.4) of all vehicles is malicious.
  - At real incidents they report the wrong type.
  - They also report false events, in one of two modes. Colluding: all attackers near the same false event report it. Independent: each attacker invents its own.
- **No street rule in SUMO.** The OpenStreetMap network has no street names, and vehicles on crossing streets also see an incident.
- **Validation rules.**
  - Majority: a cluster is accepted if at least m_min different vehicles report it.
  - Beacon: the cluster must also be reported by at least a share τ of all vehicles whose beacons stayed near it. Code: `validation.py`.

### Expected results (test runs 3–7, ρ = 0.2, colluding attackers; %)

| Clustering + validation | Congested: Accuracy / F1 / false events accepted | Free-flow: Accuracy / F1 / false events accepted |
|---|---|---|
| VEMCA + majority | 48.6 / 54.4 / 100 | 51.6 / 62.5 / 100 |
| K-Means + majority | 57.3 / 60.7 / 100 | 59.3 / 62.3 / 79.1 |
| ST-DBSCAN + majority | 54.2 / 58.9 / 98.3 | 54.9 / 62.6 / 80.8 |
| E-VEMCA + majority | 52.9 / 57.9 / 98.3 | 54.0 / 64.5 / 100 |
| VEMCA + beacon | 85.4 / 80.7 / 31.1 | 81.2 / 80.2 / 32.6 |
| K-Means + beacon | 83.7 / 71.9 / 54.8 | 74.3 / 71.3 / 63.6 |
| ST-DBSCAN + beacon | 89.5 / 82.8 / 29.1 | 83.8 / 82.5 / 25.9 |
| **E-VEMCA + beacon** | **92.6 / 87.5 / 32.6** | **84.2 / 82.8 / 25.9** |

## Paper figures and tables

| In the paper | Produced by | File |
|---|---|---|
| Fig. 3 (ARI against δ, 2D VEMCA simulator) | `make_paper_figures.py` (data from Stage 1) | `results/paper_figures/fig_pg_ari_vs_delta.pdf` |
| Fig. 4 (El-Tahrir network with the incidents) | `make_paper_figures.py` | `results/paper_figures/fig_network.pdf` |
| Fig. 6 (sensitivity to δt and δ) | `stage2_step5_sensitivity.py` + `make_paper_figures.py` | `results/paper_figures/fig_sensitivity.pdf` |
| Fig. 7 (four clustering methods, beacon validation) | `make_paper_figures.py` | `results/paper_figures/fig_compare_methods.pdf` |
| Fig. 8 (majority vs beacon validation against ρ) | `make_paper_figures.py` | `results/paper_figures/fig_sumo_rule.pdf` |
| Table 4 (message classes) | `stage2_step8_message_classes.py` | `results/stage2_message_classes.csv` |
| Table 6 (main results) | `stage2_step4_report.py` | `results/stage2_results.xlsx` |
| Table 5 (parameter grids and selected values) | `stage2_step3_evaluate.py` + `stage2_step4_report.py` | sheet *Tuned parameters* of `results/stage2_results.xlsx` |
| Stage 1 numbers of Section 4.3 | `stage1_step4_report.py` | `results/stage1_results.xlsx` |
| Processing times of Section 4.7 | `stage2_step6_timing.py` | printed; depend on the computer |

Figs. 1, 2 and 5 are not data figures (an illustration, a diagram and a SUMO screenshot). The `results/` folder holds the outputs obtained by the authors, so that your run can be compared with them.

## Files

| File | Role |
|---|---|
| `vemca_sim/` | The 2D simulator of the VEMCA study, unchanged (keep its `LICENSE` file). © 2022 sihyunglee26, MIT licence, https://github.com/sihyunglee26/Clustering-Simulation |
| `pg_run.py` | Runs the VEMCA simulator with a simulated clock and scheduled accidents, and records the real cause of every message (ground truth). |
| `methods.py` | VEMCA, E-VEMCA, K-Means (k chosen by the silhouette score) and ST-DBSCAN. |
| `sumo/tahrir.net.xml` | The SUMO network of El-Tahrir, Cairo, built from OpenStreetMap. |
| `sumo_sim.py` | One SUMO run with incidents injected through TraCI. |
| `sumo_messages.py` | V2X event messages and attackers generated from a SUMO run. |
| `validation.py` | The majority and beacon validation rules, and the metrics. |
| `stage1_step*.py`, `stage2_step*.py`, `run_stage1.py`, `run_stage2.py` | The steps above. |
| `make_paper_figures.py` | The data figures of the paper, in one common style. |

Each step file has a small **settings** block at the top.

With other Python or library versions, small differences in the numbers can appear. SUMO must be version 1.28 to give identical traffic.

The folders `data/` and `data_sumo/` are created by the step files and are not stored in the repository.
