"""Восстановление фаз захвата с точностью до 20 мс на тех же стартах."""

from scene import csv, here, np, sim, site, trial

paths = {
    n: f"logs/{n}/model_1000.pt"
    for n in ("baseline_full", "floor_strong", "my_first_run")
}
paths.update(
    {n: str(here / (n + ".pt")) for n in ("imitated", "warm_default", "warm_floor")}
)
with (here / "stages.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(
        [
            "policy",
            "seed",
            "t",
            "gap_mm",
            "width_mm",
            "ctrl_mm",
            "height_mm",
            "error_mm",
            "free",
            "gripper_box",
            "box_target",
            "robot_target_qpos",
        ]
    )
    for name, file in paths.items():
        pi = sim.build_runner(file, "cpu").get_inference_policy(device="cpu")
        for seed in range(42, 52):
            states, *_ = trial(pi, seed)
            for t, state in enumerate(states[1:], 1):
                d = state.data
                p = np.array(d.qpos[9:12])
                values = [
                    np.linalg.norm(p - d.site_xpos[site]),
                    d.qpos[7] + d.qpos[8],
                    d.ctrl[7],
                    p[2],
                    np.linalg.norm(p - state.info["target_pos"]),
                ]
                out.writerow(
                    [
                        name,
                        seed,
                        t,
                        *[round(1000 * float(x), 4) for x in values],
                        *[
                            round(float(state.metrics[k]), 6)
                            for k in (
                                "no_floor_collision",
                                "gripper_box",
                                "box_target",
                                "robot_target_qpos",
                            )
                        ],
                    ]
                )
