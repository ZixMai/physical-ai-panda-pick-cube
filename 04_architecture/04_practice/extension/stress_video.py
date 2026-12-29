"""Запись при тех же начальных условиях и генераторе шума, что и в refine.py."""

from types import SimpleNamespace

from scene import cfg, env, here, sim, torch

pi = sim.build_runner(str(here / "warm_default.pt"), "cpu").get_inference_policy(
    device="cpu"
)
for name, x, y, sigma in [
    ("shift_half", 0.26, 0.10, 0.0),
    ("noise_half", None, None, 0.0055),
]:
    torch.manual_seed(42)
    args = SimpleNamespace(episodes=10, seed=42, cube_x=x, cube_y=y, obs_noise=sigma)
    sim.run_record(env, pi, args, cfg, False, str(here / (name + ".mp4")))
