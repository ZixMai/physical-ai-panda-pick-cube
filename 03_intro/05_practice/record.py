"""Роллауты из учебного inference.py. Запись кадров потоком без VNC."""
import csv
from pathlib import Path
import sys

import imageio.v2 as iio
import jax
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import inference as sim

OUT = Path('logs/my_first_run')
cfg = sim.registry.get_default_config(sim.ENV_NAME)
sim.apply_mjx_overrides_to_playground_cfg(cfg)
env = sim.registry.load(sim.ENV_NAME, config=cfg)
reset, step = jax.jit(env.reset), jax.jit(env.step)
data = mujoco.MjData(env.mj_model)


def run(policy, name, count, video=True, **kwargs):
    rows = []
    torch.manual_seed(42)
    writer = iio.get_writer(str(OUT / (name + '.mp4')), fps=25, quality=7) if video else None
    try:
        for index in range(count):
            key = jax.random.PRNGKey(42 + index)
            traj, reward, grip, win, dist = sim.rollout_single_episode(
                env, policy, key, cfg.episode_length, isinstance(env.observation_size, dict),
                reset, step, **kwargs)
            q = np.stack([np.asarray(s.data.qpos) for s in traj])
            assert np.isfinite(q).all() and np.isfinite([reward, dist]).all()
            row = dict(seed=42+index, steps=len(traj)-1, reward=reward, grasp=int(grip),
                       success=int(win), distance_m=dist, max_z_m=q[:, 11].max(),
                       arm_travel_rad=np.linalg.norm(np.diff(q[:, :7], axis=0), axis=1).sum(),
                       displacement_m=np.linalg.norm(q[-1, 9:12]-q[0, 9:12]))
            rows.append(row)
            if writer:
                for s in traj[::2]:
                    data.qpos[:] = s.data.qpos
                    data.qvel[:] = s.data.qvel
                    data.mocap_pos[:] = s.data.mocap_pos
                    data.mocap_quat[:] = s.data.mocap_quat
                    mujoco.mj_forward(env.mj_model, data)
                    renderer.update_scene(data)
                    writer.append_data(renderer.render())
            print(name, row)
    finally:
        if writer:
            writer.close()
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        csvout = csv.DictWriter(f, fieldnames=rows[0])
        csvout.writeheader()
        csvout.writerows(rows)
    return sum(r['success'] for r in rows)


def scan(policy, name, changes, target):
    scores = []
    for i, kw in enumerate(changes):
        n = run(policy, f'{name}_probe{i}', 10, video=False, **kw)
        scores.append(abs(n-target))
    # При нулевом SR граница неопределима. Сохраняем показательный пример.
    best = int(np.argmin(scores)) if target else len(changes)-2
    print(name, 'selected', changes[best], 'target count', target)
    run(policy, name, 10, **changes[best])


with mujoco.Renderer(env.mj_model, height=480, width=640) as renderer:
    for it in map(int, sys.argv[1:]):
        torch.manual_seed(42)
        runner = sim.build_runner(str(OUT / f'model_{it}.pt'), 'cpu')
        pi = runner.get_inference_policy(device='cpu')
        run(pi, 'video' if it == 1000 else f'video_iter{it}', 3)
        if it == 1000:
            sr = run(pi, 'exp1_indomain', 10)
            scan(pi, 'exp2_far', [dict(cube_x=x, cube_y=y) for x,y in
                 [(0.15, 0.1), (0.25, 0.15), (0.45, 0.1), (0.55, 0.15)]], sr/2)
            scan(pi, 'exp3_noise', [dict(obs_noise=x) for x in (0.02,0.05,0.1,0.2)], sr/2)
