"""Проверка артефактов и воспроизведение одного общего эпизода из каждого чекпоинта."""

import csv

import imageio.v2 as iio

from clone import actor
from expert import Policy
from learn import LearnedPlanner
from report import models
from scene import here, score, sim, trial

with (here / "episodes.csv").open() as f:
    rows = {(r["run"], int(r["seed"])): r for r in csv.DictReader(f)}


def replay(pi, key):
    measured = score(trial(pi, 42), 42)
    assert all(abs(float(rows[key, 42][k]) - v) < 1e-4 for k, v in measured.items()), (
        measured
    )
    print(key, "seed 42 reproduced", measured["distance_m"])


replay(Policy(LearnedPlanner()), "course")
replay(actor(), "imitated_course")
for model in models:
    pi = sim.build_runner(str(here / (model + ".pt")), "cpu").get_inference_policy(
        device="cpu"
    )
    replay(pi, model + "_course")
    print(model, "verified")
for name in (*models, "shift_half", "noise_half", "delivery", "noise", "miss"):
    with iio.get_reader(str(here / (name + ".mp4"))) as reader:
        n = reader.count_frames()
        assert n == (76 if name == "miss" else 760)
        assert reader.get_meta_data()["fps"] == 25 and reader.get_meta_data()[
            "size"
        ] == (640, 480)
        assert all(reader.get_data(i).std() > 5 for i in [0, n // 2, n - 1])
        print(name, n, "frames OK")
