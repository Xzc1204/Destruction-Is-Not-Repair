"""Property and regression checks for the E/R/H analysis."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from interventions.metrics import ARMS, calculate, effects
from interventions.statistics import DELTA, load_panels, policy_split, reproduce

ARCHIVE = Path(__file__).resolve().parents[1] / "data/main/episodes.csv"


class FactorialTest(unittest.TestCase):
    def test_switch(self):
        score = {arm: 15 if arm[1] == "0" else -21 for arm in ARMS}
        result = effects(score)
        self.assertEqual(result["D_R"], 100)
        self.assertEqual(result["Q_R"], 100)
        self.assertEqual(result["I_RH"], 0)
        self.assertEqual(result["G"], 36)

    def test_conjunction(self):
        for rho in (0, 0.4, 1):
            score = dict.fromkeys(ARMS, -20)
            score.update({"000": 20, "100": -20 + 40 * rho})
            result = effects(score)
            self.assertAlmostEqual(result["I_RH"], 25 * (1 + rho))
            self.assertAlmostEqual(result["Q_RH"], 100 * rho)
            self.assertAlmostEqual(result["max_arm_residual"], 0)

    def test_interaction_algebra_and_direction(self):
        result = calculate(np.array([19.9, -15.2, -20.4, -20.9, -6.9, -18.3, -20.5, -20.6]))
        self.assertAlmostEqual(result["Q_RH"], 100 * 13.7 / 40.5)
        self.assertAlmostEqual(result["D_E"] + result["Q_RH"], 100)
        self.assertAlmostEqual(result[DELTA], 100 * 11.4 / 40.5)
        self.assertAlmostEqual(result["I_RH"], 28.33333333333)

    def test_disallow_incomplete_nonfinite_and_nonpositive_gaps(self):
        with self.assertRaises(ValueError):
            effects({"000": 1, "111": 0})
        for scores in (np.zeros(8), np.arange(8), [np.inf] + [0] * 7, [1, 2, 3]):
            with self.assertRaises(ValueError):
                calculate(scores)

    def test_vectorized_draws(self):
        scores = np.random.default_rng(25).uniform(-10, 10, size=(8, 10))
        scores[0], scores[-1] = 21, -21
        result = calculate(scores)
        for i in range(scores.shape[1]):
            for name, value in effects(dict(zip(ARMS, scores[:, i]))).items():
                self.assertAlmostEqual(result[name][i], value)


class PanelTest(unittest.TestCase):
    def test_known_means(self):
        data = load_panels(ARCHIVE)
        self.assertEqual(len(data), 8)
        self.assertEqual(data["B1", "late"].shape, (8, 30))
        self.assertAlmostEqual(data["B1", "late"][0].mean(), 19.86666667)
        self.assertAlmostEqual(data["X1", "late"][4].mean(), 13.3)
        self.assertNotIn(("X2", "late"), data)

    def test_reject_duplicate_incomplete_and_seed_mismatch(self):
        lines = ARCHIVE.read_text(encoding="utf-8").splitlines()
        mismatch = lines[1].replace("513482375", "17")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.csv"
            for invalid in (lines[:-1], lines + [lines[1]], [lines[0], mismatch, *lines[2:]]):
                path.write_text("\n".join(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_panels(path)

    def test_draw_count(self):
        for value in (0, -1, 2.1, True):
            with self.assertRaises(ValueError):
                reproduce({}, {}, value)

    def test_seed_blocks_preserve_shared_noise_in_policy_split(self):
        constants = {"000": 15, "111": -15, "101": -12, "insert_P": -15,
                     "insert_N": 15, "restore_P": -15, "restore_N": -15, "restore_RP": 3}
        noise = np.array([0, -2, 5, -4])
        panel = {key: baseline + noise for key, baseline in constants.items()}
        result = policy_split(panel, draws=100)
        np.testing.assert_allclose(result["Q_RP_minus_Q_R"]["paired_ci"], [50, 50])
        self.assertEqual(result["D_P"]["estimate"], 100)
        self.assertEqual(result["D_N"]["estimate"], 0)
        self.assertEqual(result["Q_P"]["estimate"], 0)
