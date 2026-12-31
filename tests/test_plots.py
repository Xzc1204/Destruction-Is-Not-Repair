"""Check plotted data against Table 1 and the rounded contrasts in Table 3."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class FigureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = json.loads((ROOT / "paper/tables.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/plot_results.py"), "--output-dir", folder],
                check=True,
            )
            cls.cube = ET.parse(Path(folder) / "results.svg").findall(".//*[@data-run]")
            cls.template = ET.parse(Path(folder) / "template.svg").findall(".//*[@data-run]")

    def test_all_scores(self):
        self.assertEqual(len(self.cube), 96)
        keys = set()
        for marker in self.cube:
            run, phase, arm = (marker.get("data-" + key) for key in ("run", "phase", "arm"))
            score = self.tables["table1"][run][phase][arm]
            keys.add((run, phase, arm))
            self.assertAlmostEqual(float(marker.get("data-score")), score)
            center = 164 if phase == "early" else 414
            self.assertAlmostEqual(float(marker.get("cy")), center - score * 4.25)
        self.assertEqual(len(keys), 96)

    def test_all_contrasts(self):
        self.assertEqual(len(self.template), 12)
        keys = set()
        for marker in self.template:
            run, phase = marker.get("data-run"), marker.get("data-phase")
            keys.add((run, phase))
            arms = self.tables["table1"][run][phase]
            gap = arms["000"] - arms["111"]
            q = float(marker.get("data-q"))
            i = float(marker.get("data-i"))
            self.assertAlmostEqual(q, 100 * (arms["100"] - arms["111"]) / gap, delta=0.0001)
            signed = sum(value if key[1] == key[2] else -value for key, value in arms.items())
            self.assertAlmostEqual(i, 25 * signed / gap, delta=0.0001)
            if phase == "late":
                self.assertEqual(round(q, 1), self.tables["table3"][run]["Q_RH"])
                self.assertEqual(round(i, 1), self.tables["table3"][run]["I_RH"])
        self.assertEqual(len(keys), 12)


if __name__ == "__main__":
    unittest.main()
