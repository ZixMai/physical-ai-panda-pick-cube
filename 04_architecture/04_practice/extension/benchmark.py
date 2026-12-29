"""Проверка всех трёх моделей через штатный загрузчик учебного репозитория."""

import sys
import time

from scene import evaluate, here, sim

for name in ["imitated", "warm_default", "warm_floor"]:
    path = here / (name + ".pt")
    if "--await-training" in sys.argv:
        for i in range(120):
            if path.exists():
                time.sleep(1)
                break
            time.sleep(3)
    print("loading", name)
    pi = sim.build_runner(str(path), "cpu").get_inference_policy(device="cpu")
    for split, start, n in [
        ("course", 42, 10),
        ("holdout", 1000, 100),
        ("test", 2000, 100),
    ]:
        evaluate(pi, range(start, start + n), name + "_" + split, split == "course")
