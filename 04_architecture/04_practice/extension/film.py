"""Запись реальных состояний контрольных эпизодов без изменения физики."""

import imageio.v2 as iio

from expert import Policy
from learn import LearnedPlanner
from scene import csv, here, m, mj, score, torch, trial


def record(renderer, pi, name, seeds, ref, **params):
    torch.manual_seed(42)
    data = mj.MjData(m)
    with (here / (ref + ".csv")).open() as f:
        rows = {int(r["seed"]): r for r in csv.DictReader(f)}
    frames = 0
    file = str(here / (name + ".mp4"))
    with iio.get_writer(file, fps=25, quality=8) as writer:
        for seed in seeds:
            pi.restart()
            ep = trial(pi, seed, **params)
            measured = score(ep, seed)
            assert all(float(rows[seed][k]) == v for k, v in measured.items())
            print(name, seed, measured["success"], measured["distance_m"])
            for state in ep[0][::2]:
                data.qpos[:] = state.data.qpos
                data.qvel[:] = state.data.qvel
                data.mocap_pos[:] = state.data.mocap_pos
                data.mocap_quat[:] = state.data.mocap_quat
                mj.mj_forward(m, data)
                renderer.update_scene(data)
                writer.append_data(renderer.render())
                frames += 1
    with iio.get_reader(file) as v:
        assert v.count_frames() == frames and v.get_meta_data()["fps"] == 25
        assert all(v.get_data(i).std() > 5 for i in [0, frames // 2, frames - 1])
    print(name, frames, "frames verified")


if __name__ == "__main__":
    pi = Policy(LearnedPlanner())
    with mj.Renderer(m, height=480, width=640) as renderer:
        record(renderer, pi, "delivery", range(42, 52), "course")
        record(renderer, pi, "miss", [1062], "holdout")
        record(renderer, pi, "noise", range(42, 52), "noise_0.014", obs_noise=0.014)
