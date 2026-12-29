"""Оценка без GUI через тот же rollout, который используется в inference.py."""
import argparse
import csv
from pathlib import Path
import sys

import jax
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import inference as sim

OUT = Path(__file__).resolve().parent / "results"


def evaluate(checkpoint, trials, episodes):
    runner = sim.build_runner(str(checkpoint), "cpu")
    policy = runner.get_inference_policy(device="cpu")
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    sim.apply_mjx_overrides_to_playground_cfg(cfg)
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    print("Observation and action dimensions:", env.observation_size, env.action_size)
    for name, changes in trials.items():
        torch.manual_seed(42)
        rows = []
        for seed in range(42, 42 + episodes):
            trajectory, reward, grasp, success, error = sim.rollout_single_episode(
                env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
                isinstance(env.observation_size, dict), reset, step, **changes
            )
            xyz = np.stack([sim._box_pos(s) for s in trajectory])
            arm = np.stack([np.asarray(s.data.qpos[:7]) for s in trajectory])
            assert np.isfinite([reward, error, *xyz.ravel()]).all()
            row = dict(seed=seed, steps=len(trajectory)-1, reward=reward,
                       grasp=int(grasp), success=int(success), distance_m=error,
                       max_z_m=xyz[:, 2].max(), displacement_m=np.linalg.norm(xyz[-1]-xyz[0]),
                       arm_travel_rad=np.linalg.norm(np.diff(arm, axis=0), axis=1).sum())
            rows.append(row)
            print(name, row)
        with (OUT / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--iteration", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--robustness", action="store_true")
    args = parser.parse_args()
    trials = {args.name: {}}
    if args.robustness:
        trials.update(shift_xy={"cube_x": 0.5, "cube_y": 0.1},
                      noise_small={"obs_noise": 0.01}, noise_large={"obs_noise": 0.1})
    evaluate(Path("logs") / args.name / f"model_{args.iteration}.pt", trials, args.episodes)
