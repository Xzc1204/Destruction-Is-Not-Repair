"""Regression checks for matched two-task evaluations and source replication."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_replication as replication


class ReplicationTest(unittest.TestCase):
    def test_recompute(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_replication.py"), "--json"],
            capture_output=True, text=True, check=True,
        )
        values = json.loads(result.stdout)
        self.assertEqual(values["table_4"]["original"], {"pong": 23.97, "breakout": -21.1})
        self.assertEqual(values["second_source"]["late_RH_percent"], 20.87)
        self.assertEqual(values["timeline"]["64"]["pong_101"], -20.5)

    def test_bad_panels(self):
        content = replication.DATA.read_text(encoding="utf-8").splitlines()
        swapped = content[1].split(",")
        swapped[-2] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            for name, lines in {
                "incomplete": content[:-1],
                "duplicate": [*content, content[1]],
                "wrong seed": [content[0], ",".join(swapped), *content[2:]],
            }.items():
                with self.subTest(name=name):
                    path.write_text("\n".join(lines), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        replication.read_panels(path)

    def test_nonpositive_gap(self):
        panels = replication.read_panels(replication.DATA)
        panels["second", 20000, "pong", "000"] = panels["second", 20000, "pong", "111"]
        with self.assertRaisesRegex(ValueError, "Nonpositive gap"):
            replication.source_checks(panels)


if __name__ == "__main__":
    unittest.main()
