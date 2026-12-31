"""Recalculate the main tables and the Breakout bootstrap on CPU."""

import argparse
import json
from pathlib import Path

from interventions.statistics import DELTA, REPLICATES, load_panels, reproduce

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/main/episodes.csv"
TABLES = ROOT / "paper/tables.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=REPLICATES)
    parser.add_argument("--output", type=Path, help="Save all unrounded results in a new JSON file")
    args = parser.parse_args()
    entries = json.loads(TABLES.read_text(encoding="utf-8"))
    result = reproduce(load_panels(CSV), entries["table1"], args.draws)
    print("Table 3 from rounded Table 1 (late recovery, % of G)")
    print("Run     Q_E     Q_R     Q_H    Q_ER    Q_EH    Q_RH")
    for run, values in result["from_rounded_means"].items():
        row = [values["late"]["Q_" + x] for x in ("E", "R", "H", "ER", "EH", "RH")]
        print(f"{run}  " + "".join(f"{v:7.1f} " for v in row).rstrip())
    print(f"Breakout Q_RH - Q_R from paired episodes ({args.draws:,} draws, percentage points)")
    for stage, metrics in result["breakout_two_level"].items():
        delta = metrics[DELTA]
        lo, hi = delta["paired_ci"]
        a, b = delta["run_t_ci"]
        print(f"{stage}: {delta['mean']:.2f}, two-level [{lo:.2f}, {hi:.2f}], run t [{a:.2f}, {b:.2f}]")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
