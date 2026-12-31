"""Analyze a new Pong panel independently of the paper's recorded scores."""

import argparse
import json
from pathlib import Path

from interventions.panel import analyze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.draws), indent=2, allow_nan=False))
