"""Немодифицированная сцена Практикума и единая процедура проверки."""

import csv
import sys
from pathlib import Path

import jax
import mujoco as mj
import numpy as np
import torch  # noqa: F401

here = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
import inference as sim

cfg = sim.registry.get_default_config(sim.ENV_NAME)
sim.apply_mjx_overrides_to_playground_cfg(cfg)
env = sim.registry.load(sim.ENV_NAME, config=cfg)
m = env.mj_model
site = m.site("gripper").id
reset, step = jax.jit(env.reset), jax.jit(env.step)


def trial(pi, seed, **kw):
    return sim.rollout_single_episode(
        env, pi, jax.random.PRNGKey(seed), cfg.episode_length, False, reset, step, **kw
    )


def score(ep, seed, verbose=False):
    tr, reward, grasp, success, dist = ep
    obs = np.array([s.obs for s in tr])
    assert np.isfinite(obs).all()
    g = np.array([s.data.site_xpos[site] for s in tr])
    gap = np.linalg.norm(obs[:, 9:12] - g, axis=1)
    if verbose:
        print("seed", seed, "box", obs[0, 9:12], "target", tr[0].info["target_pos"])
        for t in range(0, len(tr), 10):
            print(
                t,
                "hand",
                g[t].round(3),
                "box",
                obs[t, 9:12].round(3),
                "gap",
                round(gap[t], 3),
                "jaw",
                round(float(obs[t, 7:9].sum()), 4),
                "ctrl",
                round(float(tr[t].data.ctrl[7]), 4),
            )
    return {
        "seed": seed,
        "steps": len(tr) - 1,
        "reward": round(reward, 3),
        "success": int(success),
        "grasp": int(grasp),
        "distance_m": round(dist, 6),
        "peak_z": round(float(obs[:, 11].max()), 6),
        "min_gap": round(float(gap.min()), 6),
        "reached": int(tr[-1].info["reached_box"]),
        "lift_8cm": int(obs[:, 11].max() > 0.08),
        "closed": int(min(s.data.ctrl[7].item() for s in tr) < 0.01),
        "final_width": round(float(obs[-1, 7:9].sum()), 6),
    }


def evaluate(pi, seeds, name, verbose=False, **kw):
    rows = []
    for seed in seeds:
        if hasattr(pi, "restart"):
            pi.restart()
        row = score(trial(pi, seed, **kw), seed, verbose and seed == seeds[0])
        rows.append(row)
        if verbose:
            print(row)
    with (here / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        name,
        len(rows),
        {
            k: round(sum(r[k] for r in rows) / len(rows), 5)
            for k in rows[0]
            if k != "seed"
        },
    )
    return rows


if __name__ == "__main__":
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    print("home", d.site_xpos[site], d.site_xmat[site].reshape(3, 3), d.qfrc_bias)
    print("pad", d.geom("left_finger_pad").xpos)
    np.set_printoptions(precision=4)
    for k in [*range(42, 52), *range(100, 110)]:
        s = reset(jax.random.PRNGKey(k))
        print(k, np.asarray(s.data.qpos[9:12]), np.asarray(s.info["target_pos"]))
    for name in ["my_first_run", "baseline_full", "floor_strong"]:
        runner = sim.build_runner("logs/" + name + "/model_1000.pt", "cpu")
        evaluate(runner.get_inference_policy(device="cpu"), range(42, 52), name, True)
