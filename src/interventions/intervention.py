"""Closed-loop interventions on saved Dreamer agents. No gradient updates."""

from copy import deepcopy
from pathlib import Path
import pickle

import numpy as np

from .components import owner, validate_pair


CUBE = tuple(f"{n:03b}" for n in range(8))
# Sets list the *adapted* groups. The complement comes from the Pong source.
AUXILIARY = {
    "insert_P": "P",
    "insert_N": "N",
    "restore_P": "ERN",
    "restore_N": "ERP",
    "restore_RP": "EN",
}


def adapted_groups(arm: str) -> frozenset[str]:
    if arm in AUXILIARY:
        return frozenset(AUXILIARY[arm])
    if arm not in CUBE:
        raise ValueError(f"Unknown intervention: {arm!r}")
    return frozenset("".join(g for g, bit in zip(("E", "R", "PN"), arm) if bit == "1"))


def splice(source: dict, adapted: dict, arm: str, *, counters: str) -> dict:
    """Copy a full payload with the adapted optimizer and explicit RNG counters."""
    if counters not in ("source", "adapted"):
        raise ValueError("Select source or adapted counters")
    groups = adapted_groups(arm) | {"OPT"}
    validate_pair(source["params"], adapted["params"])
    params = {}
    for key in source["params"]:
        donor = adapted if owner(key) in groups else source
        params[key] = np.array(donor["params"][key], copy=True)
    selected = source if counters == "source" else adapted
    return {"params": params, "counters": deepcopy(selected["counters"])}


def checkpoint_dir(path: Path) -> Path:
    path = path.resolve(strict=True)
    if not (path / "agent.pkl").is_file() or not (path / "done").is_file():
        raise ValueError(f"Incomplete checkpoint: {path}")
    return path


def load_agent(path: Path) -> dict:
    """Read a trusted, unsharded Elements agent. Pickle can execute arbitrary code."""
    with (checkpoint_dir(path) / "agent.pkl").open("rb") as stream:
        data = pickle.load(stream)
    if not isinstance(data, dict) or not {"params", "counters"} <= data.keys():
        raise ValueError("Expected an Elements agent checkpoint")
    return data


def save_agent(path: Path, data: dict) -> None:
    """Write the unsharded Elements 3.19.1 format, marking completion last."""
    path.mkdir(parents=True, exist_ok=False)
    with (path / "agent.pkl").open("xb") as stream:
        pickle.dump(data, stream)
    (path / "done").touch(exist_ok=False)


def synthetic_pair() -> tuple[dict, dict]:
    """Construct tiny tensors with the paper's leaf counts and visible provenance."""
    from .components import COUNTS, PREFIXES

    def endpoint(value):
        params = {}
        for group, n in COUNTS.items():
            prefixes = PREFIXES[group]
            for i in range(n):
                params[f"{prefixes[i % len(prefixes)]}{i}"] = np.array([value], np.float32)
        return {"params": params, "counters": {"actions": value}}

    return endpoint(0), endpoint(1)
