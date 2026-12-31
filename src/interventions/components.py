"""Parameter ownership for the 104 forward leaves of the Atari agent."""

from collections import Counter

import numpy as np


PREFIXES = {
    "E": ("enc/",),
    "R": ("dyn/",),
    "P": ("pol/",),
    "N": ("dec/", "rew/", "con/", "val/", "slowval/", "slowval_count/", "retnorm/"),
    "OPT": ("opt/",),
}
COUNTS = {"E": 12, "R": 27, "P": 11, "N": 54, "OPT": 184}


def owner(name: str) -> str:
    """P and N partition the heads H. OPT never participates in an intervention."""
    for group, prefixes in PREFIXES.items():
        if name.startswith(prefixes):
            return group
    raise ValueError(f"Unknown parameter prefix: {name!r}")


def validate_pair(source: dict, adapted: dict) -> None:
    """Fail before a swap if the checkpoints use different architectures."""
    if source.keys() != adapted.keys():
        raise ValueError("Endpoint parameter sets differ")
    counts = Counter(owner(name) for name in source)
    if counts != COUNTS:
        raise ValueError(f"Unexpected Dreamer partition: {dict(counts)}")
    for name, left in source.items():
        left, right = np.asarray(left), np.asarray(adapted[name])
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"Incompatible parameter at {name}")
