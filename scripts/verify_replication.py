"""Verify the supplementary Breakout experiments and the two-game costs in Table 4."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "replication" / "scores.csv"
REFERENCE = ROOT / "paper" / "replication.json"
STEPS = (8, 64, 512, 2000, 20000)
GAMES = ("pong", "breakout")
HEADER = ["branch", "updates", "game", "arm", "episode_index", "episode_seed", "score"]
CUBE = {f"{i:03b}" for i in range(8)} | {"RP"}
ROLLBACK = {"111", "101", "110", "100", "RP"}


def expected_panels():
    """Specify every observed branch, checkpoint, game and intervention."""
    for step in STEPS:
        for arm in CUBE:
            yield "timeline", step, "pong", arm
        for arm in ROLLBACK:
            yield "timeline", step, "breakout", arm
    for step in (8, 20000):
        for arm in CUBE:
            yield "second", step, "pong", arm
    yield "second", 8, "breakout", "111"
    for arm in ROLLBACK:
        yield "second", 20000, "breakout", arm
        for game in GAMES:
            yield "original", 20000, game, arm
    for opt in ("carry", "reset"):
        yield "pong_" + opt, 8, "pong", "111"
        for game in GAMES:
            yield "breakout_" + opt, 8, game, "111"


def read_panels(path):
    """Align scores by panel index after checking the seed of every observation."""
    seeds = {game: {} for game in GAMES}
    panels = {key: {} for key in expected_panels()}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != HEADER:
            raise ValueError("Unexpected score columns")
        for line, row in enumerate(reader, 2):
            branch, updates, game, arm, index, seed, score = row
            key = (branch, int(updates), game, arm)
            i, seed, score = int(index), int(seed), int(score)
            if key not in panels or not 0 <= i < 30 or i in panels[key]:
                raise ValueError(f"Unknown or duplicate observation on line {line}")
            if seed <= 0 or seeds[game].setdefault(i, seed) != seed:
                raise ValueError(f"Mismatched evaluation seed on line {line}")
            if (game == "pong" and abs(score) > 21) or (game == "breakout" and score < 0):
                raise ValueError(f"Invalid {game} score on line {line}")
            panels[key][i] = score
    if any(len(set(panel.values())) != 30 for panel in seeds.values()):
        raise ValueError("Expected 30 distinct evaluation seeds per game")
    if any(len(scores) != 30 for scores in panels.values()):
        raise ValueError("Incomplete episode panel")
    return {key: [scores[i] for i in range(30)] for key, scores in panels.items()}


def verify_overlap(path):
    """Ensure the native baseline shared with the main data stays identical."""
    with (ROOT / "data/main/episodes.csv").open(encoding="utf-8", newline="") as file:
        native = [(r["episode_seed"], int(r["score"])) for r in csv.DictReader(file)
                  if r["task_pair"] == "pong_to_breakout" and r["run"] == "seed1"
                  and r["arm"] == "NATIVE_U20000_PONG"]
    with path.open(encoding="utf-8", newline="") as file:
        paired = [(r["episode_seed"], int(r["score"])) for r in csv.DictReader(file)
                  if r["branch"] == "original" and r["game"] == "pong" and r["arm"] == "111"]
    if len(native) != 30 or sorted(native) != sorted(paired):
        raise ValueError("The native baseline in Table 4 differs from the main score file")


def source_checks(panels):
    """Reproduce the archived early and late percentile conventions exactly."""
    early = {arm: panels["second", 8, "pong", arm] for arm in CUBE}
    late = {arm: panels["second", 20000, "pong", arm] for arm in CUBE}
    gain = [a - b for a, b in zip(early["101"], early["111"], strict=True)]
    rng = random.Random(20261122)
    draws = [sum(rng.choices(gain, k=30)) / 30 for _ in range(10_000)]
    cuts = quantiles(draws, n=40, method="inclusive")

    def joint(indices):
        gap = sum(late["000"][i] - late["111"][i] for i in indices)
        if gap <= 0:
            raise ValueError("Nonpositive gap in the second-source panel")
        recovered = sum(late["100"][i] - late["111"][i] for i in indices)
        added = sum(late["100"][i] - late["101"][i] for i in indices)
        return added / 30, 100 * recovered / gap

    def interval(draws):
        ordered = sorted(draws)
        return [round(ordered[i], 2) for i in (249, 9749)]

    rng = random.Random(20261124)
    late_draws = [joint([rng.randrange(30) for _ in range(30)]) for _ in range(10_000)]
    added, recovered = joint(range(30))
    return {
        "early_R_minus_adapted": round(mean(gain), 2),
        "early_R_minus_adapted_ci95": [round(cuts[0], 2), round(cuts[-1], 2)],
        "late_RH_minus_R": round(added, 2),
        "late_RH_minus_R_ci95": interval(d[0] for d in late_draws),
        "late_RH_percent": round(recovered, 2),
        "late_RH_percent_ci95": interval(d[1] for d in late_draws),
    }


def summarize(panels):
    for (branch, step, game, arm), scores in panels.items():
        if arm == "RP" and scores != panels[branch, step, game, "100"]:
            raise ValueError(f"Policy split mismatch in {branch} at {step} on {game}")

    def value(branch, step, game, arm="111"):
        return round(mean(panels[branch, step, game, arm]), 2)

    def cost(branch, game):
        hybrid = panels[branch, 20000, game, "100"]
        adapted = panels[branch, 20000, game, "111"]
        return round(mean(a - b for a, b in zip(hybrid, adapted, strict=True)), 2)

    return {
        "eight_update_scores": {
            branch: {game: value(branch, 8, game) for game in GAMES
                     if (branch, 8, game, "111") in panels}
            for branch in ("pong_carry", "pong_reset", "breakout_carry", "breakout_reset")
        },
        "timeline": {
            str(step): {
                "pong_111": value("timeline", step, "pong"),
                "pong_101": value("timeline", step, "pong", "101"),
                "pong_001": value("timeline", step, "pong", "001"),
                "breakout_111": value("timeline", step, "breakout"),
            }
            for step in STEPS
        },
        "second_source": source_checks(panels),
        "table_4": {name: {game: cost(name, game) for game in GAMES}
                    for name in ("original", "second")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the recomputed values.")
    args = parser.parse_args()
    panels = read_panels(DATA)
    verify_overlap(DATA)
    computed = summarize(panels)
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for section, results in computed.items():
        if results != expected.get(section):
            raise SystemExit(f"{section} does not match the reference: {results}")
    digest = hashlib.sha256(DATA.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if digest != expected["scores_sha256_lf"]:
        raise SystemExit("The score file differs from the released panels.")
    if args.json:
        print(json.dumps(computed, indent=2))
    else:
        print(f"Verified {len(panels)} panels, controls, time course and second source.")
        for branch, changes in computed["table_4"].items():
            print(f"Table 4 ({branch}): Pong {changes['pong']:+.2f}, "
                  f"Breakout {changes['breakout']:+.2f}")


if __name__ == "__main__":
    main()
