"""CPU checks of checkpoint provenance, model configuration and budgets."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from interventions.components import owner
from interventions.intervention import (
    AUXILIARY, CUBE, checkpoint_dir, load_agent, save_agent, splice, synthetic_pair,
)
from interventions.training import protocol, transitions


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "atari.json"


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.source, self.adapted = synthetic_pair()

    def test_agent_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "U008"
            save_agent(folder, self.adapted)
            restored = load_agent(folder)
            for name, value in self.adapted["params"].items():
                np.testing.assert_array_equal(restored["params"][name], value)
            self.assertEqual(self.adapted["counters"], restored["counters"])
            with self.assertRaises(FileExistsError):
                save_agent(folder, self.source)

    def test_cube(self):
        self.assertEqual(len(set(CUBE)), 8)
        for arm in CUBE:
            result = splice(self.source, self.adapted, arm, counters="source")
            self.assertEqual(result["counters"]["actions"], 0)
            for name, value in result["params"].items():
                group = owner(name)
                index = {"E": 0, "R": 1, "P": 2, "N": 2}
                expected = 1 if group == "OPT" else int(arm[index[group]])
                self.assertEqual(value.item(), expected)
                self.assertFalse(np.shares_memory(value, self.adapted["params"][name]))
                self.assertFalse(np.shares_memory(value, self.source["params"][name]))

    def test_policy_split(self):
        expected = {"insert_P": 11, "insert_N": 54, "restore_P": 93, "restore_N": 50, "restore_RP": 66}
        self.assertEqual(AUXILIARY.keys(), expected.keys())
        for arm, n in expected.items():
            result = splice(self.source, self.adapted, arm, counters="adapted")
            self.assertEqual(result["counters"]["actions"], 1)
            self.assertEqual(sum(x.item() for x in result["params"].values()), 184 + n)

    def test_invalid_inputs(self):
        for arm, counters in [("012", "source"), ("001", "other")]:
            with self.assertRaises(ValueError):
                splice(self.source, self.adapted, arm, counters=counters)
        self.source["params"]["enc/0"] = np.zeros(3, dtype=np.float32)
        with self.assertRaises(ValueError):
            splice(self.source, self.adapted, "000", counters="source")
        del self.source["params"]["enc/0"]
        with self.assertRaises(ValueError):
            splice(self.source, self.adapted, "000", counters="source")
        with self.assertRaises(ValueError):
            owner("unknown/key")

    def test_protocol(self):
        spec = protocol(CONFIG)
        for update, steps in [(8, 2272), (19872, 637920), (20000, 642016), (53127, 1702080)]:
            self.assertEqual(transitions(spec, update), steps)
        for game, seed in [("pong", 20260919), ("breakout", 20261122)]:
            generated = np.random.default_rng(seed).integers(1, 2**31, 30).tolist()
            self.assertEqual(spec["panels"][game], generated)
        with self.assertRaises(ValueError):
            transitions(spec, 0)

    def test_bad_protocol(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            with self.assertRaises(ValueError):
                checkpoint_dir(Path(tmp))
            for key, bad in [("envs", 0), ("train_ratio", 1), ("checkpoints", [8])]:
                path.write_text(json.dumps({**protocol(CONFIG), key: bad}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    protocol(path)
            malformed = protocol(CONFIG)
            malformed["panels"]["pong"] = [1] * 30
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaises(ValueError):
                protocol(path)
