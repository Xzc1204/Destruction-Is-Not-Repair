"""Turn a fresh, complete evaluation into paired contrasts."""

import csv
import json
from pathlib import Path

import numpy as np

from .intervention import AUXILIARY, CUBE
from .statistics import REPLICATES, policy_split, within_run


def read_panel(directory: Path) -> dict:
    """Align each intervention by ALE seed and reject mixed counter policies."""
    plan = json.loads((directory / "completed.json").read_text(encoding="utf-8"))
    split = ("000", "111", "101", *AUXILIARY)
    if tuple(plan["arms"]) not in (CUBE, split) or plan["episodes"] != 30:
        raise ValueError("Use a complete cube or policy split with 30 seeds")
    if plan["game"] != "pong" or plan["counters"] not in ("source", "adapted"):
        raise ValueError("Expected one Pong counter policy")
    panel = {}
    order = None
    for arm in plan["arms"]:
        values = {}
        with (directory / f"{arm}.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (row["game"], row["arm"], row["counters"]) != ("pong", arm, plan["counters"]):
                    raise ValueError("Mismatched game, arm or action counters")
                seed, score = int(row["episode_seed"]), float(row["return"])
                if seed in values or not 0 < seed < 2**31 or not -21 <= score <= 21:
                    raise ValueError(f"Invalid observation in {arm}")
                values[seed] = score
        if order is None:
            order = list(values)
        if len(values) != 30 or values.keys() != set(order):
            raise ValueError("All arms must share the same 30 distinct seeds")
        panel[arm] = [values[s] for s in order]
    return panel


def analyze(directory: Path, draws=REPLICATES):
    if type(draws) is not int or draws <= 0:
        raise ValueError("Use a positive number of bootstrap draws")
    panel = read_panel(directory)
    if set(panel) == set(CUBE):
        streams = [np.random.default_rng(s) for s in (20261121, 20261123, 20261125)]
        return within_run(np.array([panel[a] for a in CUBE]), draws, *streams)
    return policy_split(panel, draws)
