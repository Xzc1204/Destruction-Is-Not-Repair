"""Shared-seed and two-level bootstrap for paired Pong evaluation panels.

Each of four transfers has pre-switch scores and two E/R/H cubes. The same
pre-switch baseline is used at both stages and across the four transfers.
"""

import csv
from pathlib import Path

import numpy as np

from .metrics import ARMS, calculate, effects

RUNS = {
    "B1": ("pong_to_breakout", "seed0"),
    "B2": ("pong_to_breakout", "seed1"),
    "B3": ("pong_to_breakout", "seed2"),
    "X1": ("pong_to_boxing", "seed3"),
}
PHASES = {"early": "EARLY", "late": "FINAL"}
REPLICATES = 10_000
PANEL_SIZE = 30
T_CRIT_DF2 = 4.302652729911275
DELTA = "Q_RH_minus_Q_R"


def load_panels(path: Path) -> dict:
    """Validate the complete 68-group archive and align all scores by seed index."""
    aliases = {value: name for name, value in RUNS.items()}
    labels = {"PRE_000", "NATIVE_U008_PONG", "NATIVE_U20000_PONG"}
    labels.update(f"{phase}_{key}" for phase in PHASES.values() for key in ARMS[1:])
    rows = {(run, arm): {} for run in RUNS for arm in labels}
    seeds = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            run = aliases.get((row["task_pair"], row["run"]))
            key = (run, row["arm"])
            index = int(row["episode_index"])
            seed = int(row["episode_seed"])
            score = int(row["score"])
            if row["eval_task"] != "atari_pong" or key not in rows:
                raise ValueError(f"Unexpected panel at line {line}")
            if index not in range(PANEL_SIZE) or index in rows[key] or not -21 <= score <= 21:
                raise ValueError(f"Duplicate or invalid score at line {line}")
            if seed < 0 or seeds.setdefault(index, seed) != seed:
                raise ValueError(f"Inconsistent evaluation seed at line {line}")
            rows[key][index] = score
    if len(set(seeds.values())) != PANEL_SIZE or any(len(x) != PANEL_SIZE for x in rows.values()):
        raise ValueError("Expected 30 distinct shared seeds in each of 68 groups")

    panels = {}
    for run in RUNS:
        for stage, phase in PHASES.items():
            names = ["PRE_000"] + [f"{phase}_{key}" for key in ARMS[1:]]
            panels[run, stage] = np.array(
                [[rows[run, name][i] for i in range(PANEL_SIZE)] for name in names], dtype=float
            )
    return panels


def interval(draws):
    """Nominal two-sided 95% percentile interval."""
    return np.percentile(draws, [2.5, 97.5]).tolist()


def _sample(matrix, indices):
    return matrix[:, indices].mean(axis=2)


def within_run(matrix, draws, paired_rng, independent_rng, sensitivity_rng):
    """Evaluate all normalized effects with matched and independent seed draws."""
    means = matrix.mean(axis=1)
    point = calculate(means)
    indices = paired_rng.integers(PANEL_SIZE, size=(draws, PANEL_SIZE))
    matched = calculate(_sample(matrix, indices))
    # Historical comparator: a different set of indices for each arm.
    independent = independent_rng.integers(PANEL_SIZE, size=(draws, 8, PANEL_SIZE))
    unpaired = calculate(np.stack([
        matrix[i, independent[:, i, :]].mean(axis=1) for i in range(8)
    ]))
    # A separate random stream isolates denominator sensitivity.
    sample = _sample(matrix, sensitivity_rng.integers(PANEL_SIZE, size=(draws, PANEL_SIZE)))
    numerator = 100 * (sample[4] - sample[5])  # old R+H (100) minus old R (101)
    gap = sample[0] - sample[7]
    if np.any(gap <= 0):
        raise ValueError("Nonpositive G in sensitivity analysis")
    return {
        "means": dict(zip(ARMS, means.tolist(), strict=True)),
        "effects": {key: float(x) for key, x in point.items()},
        "paired_ci": {key: interval(x) for key, x in matched.items()},
        "independent_ci": {key: interval(x) for key, x in unpaired.items()},
        "sensitivity": {
            "fixed_G_ci": interval(numerator / point["G"]),
            "resampled_G_ci": interval(numerator / gap),
        },
    }


def two_level(matrices, draws, rng):
    """Sample three adaptation runs and one shared panel of episode positions."""
    run_ids = rng.integers(3, size=(draws, 3))
    indices = rng.integers(PANEL_SIZE, size=(draws, PANEL_SIZE))
    means = [calculate(matrix.mean(axis=1)) for matrix in matrices]
    sampled = [calculate(_sample(matrix, indices)) for matrix in matrices]
    summary = {}
    for name in means[0]:
        estimates = np.array([item[name] for item in means])
        center = estimates.mean()
        margin = T_CRIT_DF2 * estimates.std(ddof=1) / np.sqrt(3)
        panel = np.stack([item[name] for item in sampled], axis=1)
        selected = panel[np.arange(draws)[:, None], run_ids].mean(axis=1)
        summary[name] = {
            "mean": float(center),
            "run_t_ci": [float(center - margin), float(center + margin)],
            "paired_ci": interval(selected),
        }
    return summary


def reproduce(panels, published_means, draws=REPLICATES):
    """Keep rounded Table 1 arithmetic separate from full-precision inference."""
    if type(draws) is not int or draws <= 0:
        raise ValueError("draws must be a positive integer")
    paired = np.random.default_rng(20261121)
    independent = np.random.default_rng(20261123)
    sensitivity = np.random.default_rng(20261122)
    hierarchical = np.random.default_rng(20261122)
    full = {
        run: {
            stage: within_run(panels[run, stage], draws, paired, independent, sensitivity)
            for stage in PHASES
        }
        for run in RUNS
    }
    rounded = {
        run: {stage: effects(published_means[run][stage]) for stage in PHASES}
        for run in (*RUNS, "X2", "X3")
    }
    combined = {
        stage: two_level([panels[run, stage] for run in ("B1", "B2", "B3")], draws, hierarchical)
        for stage in PHASES
    }
    return {
        "draws": draws,
        "from_rounded_means": rounded,
        "from_episodes": full,
        "breakout_two_level": combined,
    }


def policy_split(scores, draws=REPLICATES, seed=20261121):
    """Reanalyze one aligned P/N panel, keyed by arm and auxiliary intervention.

    Each column is one evaluation seed shared by all eight conditions.
    The default random seed is for fresh analyses of user-provided data.
    """
    keys = ("000", "111", "101", "insert_P", "insert_N", "restore_P", "restore_N", "restore_RP")
    matrix = np.array([scores[key] for key in keys], dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ValueError("Provide aligned finite episodes for each P/N intervention")
    if type(draws) is not int or draws <= 0:
        raise ValueError("draws must be a positive integer")

    def compute(means):
        old, new, r, insert_p, insert_n, restore_p, restore_n, rp = means
        gap = old - new
        if np.any(gap <= 0):
            raise ValueError("Positive gap required for P/N analysis")
        return {
            "D_P": 100 * (old - insert_p) / gap,
            "D_N": 100 * (old - insert_n) / gap,
            "Q_P": 100 * (restore_p - new) / gap,
            "Q_N": 100 * (restore_n - new) / gap,
            "Q_RP_minus_Q_R": 100 * (rp - r) / gap,
        }

    estimates = compute(matrix.mean(axis=1))
    n = matrix.shape[1]
    indices = np.random.default_rng(seed).integers(n, size=(draws, n))
    sampled = compute(_sample(matrix, indices))
    return {
        name: {"estimate": float(point), "paired_ci": interval(sampled[name])}
        for name, point in estimates.items()
    }
