"""STAGE 2 - STEP 8: message classes of the SUMO test runs (Table 4 of the paper; about 1-2 minutes).
Needs stage2_step2_simulate_all.py.

The messages are generated exactly as in stage2_step3_evaluate.py (same seeds), and every message is counted in one
of four classes: honest and correct, honest but misperceived (wrong type by mistake), wrong-type attack, false event.
"Accident msgs." is the share of all messages that report an accident (type 1), whatever their class.

Writes results/stage2_message_classes.csv and prints the table.
"""
import os
import pandas as pd
from sumo_messages import generate
from stage2_step3_evaluate import load, SCENARIOS, TEST, SIGMA

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [(0.0, "colluding", "none"), (0.2, "colluding", "colluding"), (0.2, "independent", "independent")]


def classes(m):
    real = m.event.str.startswith("R")
    honest = m.malicious == 0
    return {"msgs": len(m),
            "honest correct %": 100 * (honest & real & (m.is_true == 1)).mean(),
            "honest misperceived %": 100 * (honest & real & (m.is_true == 0)).mean(),
            "wrong type %": 100 * (~honest & real).mean(),
            "false event %": 100 * (~real).mean(),
            "accident msgs %": 100 * (m.type == 1).mean()}


def main():
    rows = []
    for sc in SCENARIOS:
        for rho, mode, label in CASES:
            per_run = [classes(generate(*load(sc, s), rho=rho, sigma=SIGMA, seed=1000 + s, mode=mode)[0]) for s in TEST]
            row = pd.DataFrame(per_run).mean().round(1).to_dict()
            row.update(scenario=sc, attack=label, rho=rho)
            rows.append(row)
    t = pd.DataFrame(rows)[["scenario", "attack", "rho", "msgs", "honest correct %", "honest misperceived %",
                            "wrong type %", "false event %", "accident msgs %"]]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    t.to_csv(os.path.join(HERE, "results", "stage2_message_classes.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
