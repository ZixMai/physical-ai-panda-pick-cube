from scene import evaluate, here, sim, torch

pi = sim.build_runner(str(here / "warm_default.pt"), "cpu").get_inference_policy(
    device="cpu"
)
for sigma in (0.0052, 0.0054, 0.0055, 0.0056, 0.0058):
    torch.manual_seed(42)
    evaluate(pi, range(42, 52), f"wnoise_{sigma}", obs_noise=sigma)
for x in (0.27, 0.26, 0.25, 0.24, 0.23, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95):
    evaluate(pi, range(42, 52), f"wshift_{x}", cube_x=x, cube_y=0.10)
