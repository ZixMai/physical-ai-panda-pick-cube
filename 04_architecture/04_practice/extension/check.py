"""Заранее выбранная оценка замороженного гибридного контроллера."""

import hashlib

from expert import Policy
from learn import LearnedPlanner
from scene import evaluate, here, torch

print("waypoints.pt", hashlib.sha256((here / "waypoints.pt").read_bytes()).hexdigest())
pi = Policy(LearnedPlanner())
evaluate(pi, range(42, 52), "course", True)
evaluate(pi, range(1000, 1100), "holdout")
for noise in [0.001, 0.002, 0.003, 0.005, 0.01, 0.02]:
    torch.manual_seed(42)
    evaluate(pi, range(42, 52), f"noise_{noise}", obs_noise=noise)
for x in [0.50, 0.48, 0.46, 0.44, 0.42, 0.40]:
    evaluate(pi, range(42, 52), f"shift_{x}", cube_x=x, cube_y=0.10)
