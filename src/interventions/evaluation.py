"""Evaluate one checkpoint pair over ordered Atari seed panels."""

import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path

import numpy as np

from .intervention import AUXILIARY, CUBE, checkpoint_dir, load_agent, splice
from .training import common, protocol, setup


def make_panel(native, config, game, seeds):
    """Use the experiment's reset order, including the original frame-buffer copy."""
    import ale_py
    from ale_py.roms import get_rom_path
    from embodied.envs.atari import Atari

    remaining = iter(seeds)
    folder = os.getenv("ALE_ROM_PATH")
    rom = str(Path(folder) / f"{game}.bin") if folder else get_rom_path(game)

    class PanelAtari(Atari):
        def _reset(self):
            seed = next(remaining)
            with self.LOCK:
                self.ale = ale_py.ALEInterface()
                self.ale.setLoggerMode(ale_py.LoggerMode.Error)
                self.ale.setInt(b"random_seed", seed)
                self.ale.loadROM(rom)
                self.ale.setFloat("repeat_action_probability", 0.25)
            self.rng = np.random.default_rng(seed)
            for _ in range(self.rng.integers(self.noops + 1)):
                self.ale.act(self.ACTION_MEANING.index("NOOP"))
                if self.ale.game_over():
                    self.ale.reset_game()
            self._render()
            # The archived panel copies the older frame into slot zero on reset.
            # Reversing this line would change the first observation.
            np.copyto(self.buffers[0], self.buffers[1])

    return native.wrap_env(PanelAtari(game, **config.env.atari), config)


def rollout(agent, native, config, game, seeds):
    import embodied

    factory = partial(make_panel, native, config, game, seeds)
    driver = embodied.Driver([factory], parallel=False)
    scores = []
    total = 0.0

    def record(transition, worker):
        nonlocal total
        total += float(transition["reward"])
        if transition["is_last"]:
            scores.append(total)
            total = 0.0

    try:
        driver.on_step(record)
        driver.reset(agent.init_policy)
        driver(partial(agent.policy, mode="eval"), episodes=len(seeds))
    finally:
        driver.close()
    if len(scores) != len(seeds) or not np.isfinite(scores).all():
        raise RuntimeError("Incomplete or invalid evaluation panel")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--source", type=Path, required=True, help="Trusted local checkpoint")
    parser.add_argument("--adapted", type=Path, required=True, help="Trusted local checkpoint")
    parser.add_argument("--game", choices=["pong", "breakout"], default="pong")
    parser.add_argument("--arms", choices=["cube", "split", "cost", "source"], default="cube")
    parser.add_argument("--counters", choices=["source", "adapted"], required=True)
    args = parser.parse_args()
    spec = protocol(args.config)
    seeds = spec["panels"][args.game]
    arms = {
        "cube": CUBE,
        "split": ("000", "111", "101", *AUXILIARY),
        "cost": ("111", "101", "110", "100", "restore_RP"),
        "source": ("000",),
    }[args.arms]
    plan = {"game": args.game, "arms": arms, "counters": args.counters, "episodes": len(seeds)}
    print(json.dumps(plan, indent=2))
    if args.plan:
        return
    checkpoint_dir(args.source)
    checkpoint_dir(args.adapted)
    native, config = setup(args.run, spec, args.game, spec["evaluation_seed"])
    agent = native.make_agent(config)
    source = load_agent(args.source)
    adapted = load_agent(args.adapted)
    for arm in arms:
        agent.load(splice(source, adapted, arm, counters=args.counters))
        scores = rollout(agent, native, config, args.game, seeds)
        with (args.run / f"{arm}.csv").open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["game", "arm", "counters", "episode_seed", "return"])
            for seed, score in zip(seeds, scores, strict=True):
                writer.writerow((args.game, arm, args.counters, seed, score))
        print(f"{arm}: {np.mean(scores):.3f}", flush=True)
    (args.run / "completed.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
