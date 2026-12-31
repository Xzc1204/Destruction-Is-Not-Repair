"""Exercise a small upstream JAX agent on CPU with synthetic Atari-shaped inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import elements
import numpy as np
from ruamel.yaml import YAML

from interventions.intervention import splice, load_agent, save_agent
from interventions.training import protocol, setup


class ShapeOnly:
    """Use the post-wrapper observation and action spaces without opening a ROM."""

    obs_space = {
        "image": elements.Space(np.uint8, (96, 96, 1)),
        "reward": elements.Space(np.float32),
        "is_first": elements.Space(bool),
        "is_last": elements.Space(bool),
        "is_terminal": elements.Space(bool),
    }
    act_space = {"action": elements.Space(np.int32, (), 0, 18)}

    def close(self):
        pass


def main():
    spec = protocol(Path("configs/atari.json"))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        native, cfg = setup(root / "run", spec, "pong", 1)
        modes = YAML(typ="safe").load(Path(native.__file__).with_name("configs.yaml"))
        cfg = cfg.update(modes["size1m"]).update(
            jax=dict(platform="cpu", compute_dtype="float32", prealloc=False),
            batch_size=1, batch_length=8, report_length=8,
        )
        with patch.object(native, "make_env", return_value=ShapeOnly()):
            agent = native.make_agent(cfg)
        saved = agent.save()
        save_agent(root / "test", saved)
        copy = load_agent(root / "test")
        hybrid = splice(saved, copy, "100", counters="source")
        agent.load(hybrid)
        obs = {k: np.zeros((1, *space.shape), space.dtype)
               for k, space in ShapeOnly.obs_space.items()}
        obs["is_first"][:] = True
        _, action, _ = agent.policy(agent.init_policy(1), obs, mode="eval")
        if not 0 <= int(action["action"][0]) < 18:
            raise ValueError("Unexpected action")
        print("Small upstream agent passed a checkpoint round trip, splice and policy step.")


if __name__ == "__main__":
    main()
