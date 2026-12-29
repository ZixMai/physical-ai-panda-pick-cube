"""Общий старт из имитации, затем две сопоставимые серии PPO по 101 итерации."""

from scene import Path, here, np, sim, torch

# Модуль scene добавляет учебный репозиторий в sys.path.
# isort: split
import random
import sys

import train

name = sys.argv[1]
weight = {"warm_default": 0.25, "warm_floor": 2.5}[name]
if (Path("logs") / name).exists():
    raise FileExistsError(name)
sys.argv = [
    "train.py",
    "--num_envs",
    "64",
    "--max_iters",
    "101",
    "--save_interval",
    "50",
    "--exp_name",
    name,
    "--device",
    "cpu",
    "--seed",
    "1",
]
random.seed(1)
np.random.seed(1)
torch.manual_seed(1)


def setup(config):
    sim.apply_mjx_overrides_to_playground_cfg(config)
    config.reward_config.scales.no_floor_collision = weight
    print("no_floor_collision", weight)


def ppo_config(obs):
    c = sim.build_runner_cfg(obs)
    c["algorithm"].update(schedule="fixed", learning_rate=1e-5, entropy_coef=0.0)
    c["actor"]["distribution_cfg"]["init_std"] = 0.055
    return c


class WarmRunner(sim.OnPolicyRunner):
    def learn(self, *args, **kwargs):
        net = self.alg.get_policy().mlp
        net.load_state_dict(torch.load(here / "clone.pt", weights_only=True))
        net[0].requires_grad_(False)
        if name == "warm_default":
            data = self.alg.save()
            data.update(
                iter=-1, infos={"method": "Supervised actor only, untrained critic"}
            )
            torch.save(data, here / "imitated.pt")
        super().learn(*args, **kwargs)


train.apply_mjx_overrides_to_playground_cfg = setup
train.build_runner_cfg = ppo_config
train.OnPolicyRunner = WarmRunner
train.main()
