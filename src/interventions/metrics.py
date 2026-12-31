"""Factorial contrasts for an old/adapted encoder, dynamics and head cube."""

from collections.abc import Mapping
from itertools import combinations, product

import numpy as np

ARMS = tuple("".join(bits) for bits in product("01", repeat=3))
INSERT = {"E": "100", "R": "010", "H": "001"}
RESTORE = {"E": "011", "R": "101", "H": "110", "ER": "001", "EH": "010", "RH": "100"}


def calculate(values):
    """Evaluate one cube (8,) or many (8, draws) in lexicographic arm order.

    Effects use percentage points of the old-to-adapted gap. Reject nonpositive
    gaps in this forgetting analysis. Use raw returns for near-zero gaps.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim not in (1, 2) or values.shape[0] != 8 or not values.size:
        raise ValueError("Expected (8,) or (8, draws) scores")
    if not np.isfinite(values).all():
        raise ValueError("Every arm must have a finite score")
    scores = dict(zip(ARMS, values, strict=True))
    old, new = scores["000"], scores["111"]
    gap = old - new
    if np.any(gap <= 0):
        raise ValueError("Normalized recovery requires positive G = J000 - J111")

    result = {"G": gap}
    for x, arm in INSERT.items():
        result[f"D_{x}"] = 100 * (old - scores[arm]) / gap
    for x, arm in RESTORE.items():
        result[f"Q_{x}"] = 100 * (scores[arm] - new) / gap
    for x in "ERH":
        result[f"A_{x}"] = result[f"D_{x}"] - result[f"Q_{x}"]

    for order in (1, 2, 3):
        for dims in combinations(range(3), order):
            name = "".join("ERH"[i] for i in dims)
            contrast = sum(
                (-1) ** sum(key[i] == "0" for i in dims) * value
                for key, value in scores.items()
            )
            prefix = "M" if order == 1 else "I"
            result[f"{prefix}_{name}"] = 25 * contrast / gap

    for pair, base in (("RH", "R"), ("EH", "E"), ("ER", "E")):
        result[f"Q_{pair}_minus_Q_{base}"] = result[f"Q_{pair}"] - result[f"Q_{base}"]
    residuals = {
        key: 100 * (score - new) / gap
        for key, score in scores.items() if key not in ("000", "100", "111")
    }
    result["template_IRH"] = 25 + result["Q_RH"] / 4
    result["max_arm_residual"] = np.max(np.abs(list(residuals.values())), axis=0)

    # Cross-check the algebra on every draw, including the three-way contrast.
    for x in "ERH":
        pairs = [result[f"I_{pair}"] for pair in ("ER", "EH", "RH") if x in pair]
        np.testing.assert_allclose(result[f"A_{x}"], 2 * sum(pairs), atol=1e-10)
    total = sum(result[f"M_{x}"] for x in "ERH") + result["I_ERH"]
    np.testing.assert_allclose(total, -100, atol=1e-10)
    error = (2 * residuals["011"] - sum(residuals.values())) / 4
    np.testing.assert_allclose(result["I_RH"], result["template_IRH"] + error, atol=1e-10)
    return result


def effects(means: Mapping[str, float]) -> dict[str, float]:
    """Return raw G, normalized effects and template diagnostics for eight arm means."""
    if set(means) != set(ARMS):
        raise ValueError("Expected exactly the eight E/R/H labels 000 through 111")
    values = np.asarray([means[key] for key in ARMS], dtype=float)
    if values.ndim != 1:
        raise ValueError("Provide a scalar mean for each arm")
    return {name: float(value) for name, value in calculate(values).items()}
