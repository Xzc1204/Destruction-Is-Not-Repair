"""Update-indexed DreamerV3 reruns using the public Atari implementation."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from .intervention import checkpoint_dir, load_agent, save_agent


def protocol(path: Path) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in dict(batch_size=16, batch_length=64, envs=16, train_ratio=32,
                              prefill=2048, source_updates=53127, evaluation_seed=0).items():
        if type(spec.get(key)) is not int or spec[key] != expected:
            raise ValueError(f"Expected {key}={expected}")
    if spec.get("checkpoints") != [8, 20000]:
        raise ValueError("Expected early and late checkpoint schedule")
    for game in ("pong", "breakout"):
        panel = spec["panels"][game]
        if len(panel) != 30 or len(set(panel)) != 30 or any(
            type(seed) is not int or not 0 < seed < 2**31 for seed in panel
        ):
            raise ValueError(f"Invalid {game} seed panel")
    if not spec.get("sha256_lf") or len(spec.get("upstream", "")) != 40:
        raise ValueError("Missing upstream source manifest")
    return spec


def transitions(spec: dict, update: int) -> int:
    """Count individual environment transitions including the replay prefill."""
    if type(update) is not int or update < 1:
        raise ValueError("Expected a positive learner update")
    stride = spec["batch_size"] * spec["batch_length"] // spec["train_ratio"]
    return spec["prefill"] + (update - 1) * stride


def check_upstream(directory: Path, spec: dict):
    for filename, expected in spec["sha256_lf"].items():
        payload = (directory / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected {filename}. Use DreamerV3 {spec['upstream']}")


def setup(run, spec, game, seed):
    import dreamerv3
    root = Path(dreamerv3.__file__).resolve().parent.parent
    check_upstream(root, spec)
    import dreamerv3.main as native
    import elements
    import portal
    from ruamel.yaml import YAML

    modes = YAML(typ="safe").load(root / "dreamerv3" / "configs.yaml")
    defaults = modes["defaults"]
    defaults["jax"].update(precompile=False, profiler=False)
    config = elements.Config(defaults).update(modes["atari"]).update(
        task=f"atari_{game}", seed=seed, logdir=str(run.resolve()),
        batch_size=spec["batch_size"], batch_length=spec["batch_length"],
    )
    portal.setup(ipv6=config.ipv6)
    run.mkdir(parents=True, exist_ok=False)
    return native, config


def train(args, spec, schedule):
    import embodied

    if args.source:
        checkpoint_dir(args.source)
    native, config = setup(args.run, spec, args.game, args.seed)
    agent = native.make_agent(config)
    if args.source:
        # Loading only the agent leaves replay empty. The reset condition also
        # restarts the optimizer's warmup while preserving the action counter.
        if args.optimizer == "reset":
            agent.load(load_agent(args.source), regex=r"^(?!opt/)")
        else:
            agent.load(load_agent(args.source))
    initial = int(agent.n_updates)
    replay = native.make_replay(config, "replay")
    options = {"use_seed": True} if args.fixed_env_seeds else {}
    envs = [partial(native.make_env, config, i, **options) for i in range(spec["envs"])]
    driver = embodied.Driver(envs, parallel=False)
    driver.on_step(replay.add)
    driver.reset(agent.init_policy)
    stream = iter(agent.stream(native.make_stream(config, replay, "train")))
    state = agent.init_train(spec["batch_size"])
    policy = partial(agent.policy, mode="train")
    steps = 0
    try:
        for update in range(1, schedule[-1] + 1):
            target = transitions(spec, update)
            driver(policy, steps=target - steps)
            steps = target
            if len(replay) < spec["batch_size"] * spec["batch_length"]:
                raise RuntimeError("Insufficient replay at the recorded prefill")
            state, outputs, _ = agent.train(state, next(stream))
            if "replay" in outputs:
                replay.update(outputs["replay"])
            if int(agent.n_updates) != initial + update:
                raise RuntimeError("Agent update counter drift")
            if update in schedule:
                dest = args.run / f"U{update:03d}"
                save_agent(dest, agent.save())
                print(f"{dest}: {steps} transitions, {update} updates", flush=True)
    finally:
        driver.close()


def common(parser):
    parser.add_argument("--run", type=Path, required=True, help="New output directory")
    parser.add_argument("--config", type=Path, default=Path("configs/atari.json"))
    parser.add_argument("--plan", action="store_true", help="Print the schedule without JAX or ALE")


def main(adapt=False):
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--seed", type=int, required=True)
    if adapt:
        parser.add_argument("--source", type=Path, required=True, help="Trusted agent checkpoint")
        parser.add_argument("--game", choices=("pong", "breakout", "boxing"), required=True)
        parser.add_argument("--optimizer", choices=("carry", "reset"), default="carry")
        parser.add_argument("--fixed-env-seeds", action="store_true")
        parser.add_argument("--updates", type=int, nargs="+", help="Increasing relative boundaries")
    else:
        parser.set_defaults(game="pong", source=None, optimizer="new", fixed_env_seeds=False)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("Invalid training seed")
    spec = protocol(args.config)
    schedule = (args.updates or spec["checkpoints"]) if adapt else [spec["source_updates"]]
    if schedule != sorted(set(schedule)) or schedule[0] < 1:
        parser.error("Checkpoint boundaries must be increasing positive integers")
    plan = {
        "game": args.game, "seed": args.seed, "optimizer": args.optimizer,
        "fixed_env_seeds": args.fixed_env_seeds, "upstream": spec["upstream"],
        "transitions_by_update": {t: transitions(spec, t) for t in schedule},
    }
    print(json.dumps(plan, indent=2))
    if not args.plan:
        train(args, spec, schedule)
        (args.run / "completed.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
