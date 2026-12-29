from expert import Policy
from learn import LearnedPlanner
from scene import evaluate, torch

pi = Policy(LearnedPlanner())
for sigma in [0.012, 0.014, 0.016, 0.018]:
    torch.manual_seed(42)
    evaluate(pi, range(42, 52), f"noise_{sigma}", obs_noise=sigma)
for x in [0.38, 0.36, 0.34, 0.32, 0.30, 0.28, 0.26]:
    evaluate(pi, range(42, 52), f"shift_{x}", cube_x=x, cube_y=0.10)
