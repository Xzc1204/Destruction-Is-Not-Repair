"""A new model evaluation must preserve the pairing of episode seeds."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from interventions.intervention import CUBE, AUXILIARY
from interventions.panel import analyze


class PanelTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def emit(self, arms, corrupt=False):
        plan = dict(arms=arms, episodes=30, game="pong", counters="source")
        (self.directory / "completed.json").write_text(json.dumps(plan), encoding="utf-8")
        for arm in arms:
            with (self.directory / f"{arm}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["game", "arm", "counters", "episode_seed", "return"])
                for seed in (range(30, 0, -1) if arm == "111" else range(1, 31)):
                    score = seed % 5 + (12 if arm == "000" else -13)
                    if corrupt and seed == 2 and arm == "101":
                        seed = 1
                    writer.writerow(["pong", arm, "source", seed, score])

    def test_shared_noise(self):
        self.emit(CUBE)
        result = analyze(self.directory, 100)
        self.assertEqual(result["paired_ci"]["G"], [25, 25])

    def test_split(self):
        self.emit(["000", "111", "101", *AUXILIARY])
        self.assertEqual(analyze(self.directory, 100)["D_P"]["estimate"], 100)

    def test_duplicate(self):
        self.emit(CUBE, corrupt=True)
        with self.assertRaises(ValueError):
            analyze(self.directory, 20)
