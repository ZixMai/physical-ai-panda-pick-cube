"""Меняется один фактор на серию. Уровень шума и координаты задаёт inference.py."""

from scene import evaluate, here, sim, torch

pi = sim.build_runner(str(here / "warm_default.pt"), "cpu").get_inference_policy(
    device="cpu"
)
for sigma in (0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010, 0.015, 0.020):
    torch.manual_seed(42)
    evaluate(pi, range(42, 52), f"wnoise_{sigma}", obs_noise=sigma)
for x in (0.50, 0.46, 0.42, 0.40, 0.38, 0.36, 0.34, 0.32, 0.30, 0.28):
    evaluate(pi, range(42, 52), f"wshift_{x}", cube_x=x, cube_y=0.10)
