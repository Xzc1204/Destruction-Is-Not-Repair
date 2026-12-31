"""Verify the published precision of Tables 1-3 and the two-level analysis."""

import csv
import hashlib
import json

import numpy as np

from interventions.metrics import ARMS
from interventions.statistics import DELTA, PHASES, RUNS, load_panels, reproduce
from reproduce_tables import CSV, TABLES

DIGEST = "506ec7b7682e70379d0e8abf8e945fe12a95253a429bffad5e9dc667448f7687"
ALL_RUNS = (*RUNS, "X2", "X3")
FACTORIAL = ("A_E", "A_R", "A_H", "I_RH", "I_ER", "I_EH", "I_ERH")
REPAIRS = ("Q_E", "Q_R", "Q_H", "Q_ER", "Q_EH", "Q_RH", "I_RH", "template_IRH", "max_arm_residual")


def compare(actual, expected, decimals, label):
    """Accept at most half a unit in the last published place, with float slack."""
    a = np.asarray(actual, dtype=float)
    b = np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Invalid or incomplete values for {label}")
    if np.any(abs(a - b) > 0.5 * 10 ** -decimals + 1e-10):
        raise ValueError(f"{label}: computed {actual}, manuscript {expected}")


def verify(tables, result):
    for run in ALL_RUNS:
        rounded = result["from_rounded_means"][run]
        if run in RUNS:
            panel = result["from_episodes"][run]
            for phase in PHASES:
                for key in ARMS:
                    compare(panel[phase]["means"][key], tables["table1"][run][phase][key],
                            1 if run.startswith("B") else 2, f"Table 1 {run} {phase} {key}")
        for key in FACTORIAL:
            if run in RUNS:
                late = result["from_episodes"][run]["late"]
                value = [late["effects"][key], *late["paired_ci"][key]]
            else:
                value = rounded["late"][key]
            compare(value, tables["table2"][run][key], 1, f"Table 2 {run} {key}")
        for key in REPAIRS:
            compare(rounded["late"][key], tables["table3"][run][key], 1, f"Table 3 {run} {key}")

    per_run = result["from_episodes"]
    gains = [per_run[run]["late"]["effects"][DELTA] for run in ("B1", "B2", "B3")]
    compare(gains, [28.11, 63.56, 38.25], 2, "Late gains")
    reference = result["breakout_two_level"]["late"][DELTA]
    compare(reference["mean"], 43.31, 2, "Late gain")
    compare(reference["paired_ci"], [26.88, 62.73], 2, "Two-level CI")
    compare(reference["run_t_ci"], [-2.05, 88.66], 2, "Run-level t interval")
    shifts = [
        abs(a - b)
        for phases in per_run.values()
        for row in phases.values()
        for a, b in zip(row["sensitivity"]["fixed_G_ci"], row["sensitivity"]["resampled_G_ci"])
    ]
    compare(max(shifts), 0.44, 2, "Fixed-gap sensitivity")


def verify_boxing_target():
    checkpoints = {"BOXING_U000": -11.27, "BOXING_U008": -18.60, "BOXING_U20000": 91.43}
    scores = {arm: {} for arm in checkpoints}
    with CSV.with_name("boxing_target.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index = int(row["episode_index"])
            arm = row["arm"]
            if (row["eval_task"] != "atari_boxing" or row["run"] != "seed3"
                    or row["task_pair"] != "pong_to_boxing" or arm not in scores
                    or index not in range(30) or index in scores[arm]):
                raise ValueError("Invalid Boxing Run 1 target episode")
            scores[arm][index] = float(row["score"])
    for arm, reference in checkpoints.items():
        if len(scores[arm]) != 30:
            raise ValueError(f"Incomplete Boxing panel for {arm}")
        compare(np.mean(list(scores[arm].values())), reference, 2, arm)


def main():
    digest = hashlib.sha256(CSV.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != DIGEST:
        raise ValueError("Archived scores differ from the released 2,040-row panel")
    tables = json.loads(TABLES.read_text(encoding="utf-8"))
    result = reproduce(load_panels(CSV), tables["table1"])
    verify(tables, result)
    verify_boxing_target()
    print("Boxing Run 1 target means: -11.27, -18.60 and 91.43 (90 episodes).")
    print("Table 1: 64 means from 4 runs. Boxing 2-3 have 32 transcribed means only.")
    print("Table 2: 42 estimates, including 28 paired 95% intervals from 10,000 draws.")
    print("Table 3: 54 entries from rounded means. All factorial identities passed.")
    print("Breakout late gain: 43.31 pp [26.88, 62.73]. Run t interval [-2.05, 88.66].")
    print("Maximum fixed-gap endpoint shift: 0.44 pp. Original P/N split: summary only.")


if __name__ == "__main__":
    main()
