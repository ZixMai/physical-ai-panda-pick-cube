"""Оцениваем две политики по обеим формулам, не меняя траекторий."""
import csv
from pathlib import Path
from statistics import mean
import sys
import jax
import torch

sys.path.insert(0, str(Path.cwd()))
import inference as sim

cfg = sim.registry.get_default_config(sim.ENV_NAME)
sim.apply_mjx_overrides_to_playground_cfg(cfg)
env = sim.registry.load(sim.ENV_NAME, config=cfg)
reset, step = jax.jit(env.reset), jax.jit(env.step)
rows = []
out = Path(__file__).resolve().parent / "results"
for name in ("baseline_full", "floor_strong"):
    torch.manual_seed(42)
    pi = sim.build_runner(f"logs/{name}/model_1000.pt", "cpu").get_inference_policy(device="cpu")
    with (out / f"{name}.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    for trial in trials:
        seed = int(trial["seed"])
        states, total, _, _, _ = sim.rollout_single_episode(
            env, pi, jax.random.PRNGKey(seed), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        assert abs(float(trial["reward"]) - total) < 1e-5
        safe = sum(float(s.metrics['no_floor_collision']) for s in states[1:])
        assert 0 <= safe <= len(states)-1
        rows.append(dict(name=name, seed=seed, steps=len(states)-1, free_steps=safe,
                         default_return=total, changed_return=total+2.25*safe))
    print(name, {k:mean(r[k] for r in rows if r['name']==name)
                 for k in ('free_steps','default_return','changed_return')})
with (out / 'rescore.csv').open('w',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
