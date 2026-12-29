"""Наглядное сравнение действий на одном и том же старте."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import csv

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
with (here / "stages.csv").open() as f:
    data = [r for r in csv.DictReader(f) if r["seed"] == "42"]
fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)
fig.subplots_adjust(top=0.805, bottom=0.09, left=0.1, right=0.965, hspace=0.38)
fig.text(0.1, 0.94, "Когда закрывать захват", size=22, weight="bold", color="#182d40")
fig.text(
    0.1,
    0.898,
    "PandaPickCube   /   один старт (seed 42)   /   150 шагов по 20 мс",
    size=12,
    color="#37546d",
)
names = [
    ("baseline_full", "PPO с нуля, 64 среды", "#b2482a"),
    ("my_first_run", "PPO с нуля, 256 сред", "#49689c"),
    ("warm_default", "Имитация + PPO, 64 среды", "#00826e"),
]
panels = [
    ("width_mm", "Раскрытие пальцев, мм", 40, "ширина куба"),
    ("height_mm", "Высота центра куба, мм", 200, "порог подъёма"),
    ("error_mm", "Расстояние от куба до цели, мм", 50, "порог доставки"),
]
for axis, (field, title, threshold, note) in zip(axes, panels):
    axis.axhline(threshold, color="#76838e", ls="--", lw=1)
    for name, label, color in names:
        ys = [float(r[field]) for r in data if r["policy"] == name]
        assert len(ys) == 150
        axis.plot(np.arange(1, 151) * 0.02, ys, label=label, color=color, lw=2.3)
    axis.set_title(title, loc="left", size=11, weight="bold", color="#182d40")
    axis.set_xlim(0, 3)
    axis.spines[:].set_visible(False)
    axis.grid(axis="x", alpha=0.16)
    axis.tick_params(length=0, pad=6, colors="#40566b")
    axis.text(
        0.04,
        threshold,
        note,
        va="bottom",
        fontsize=9,
        color="#48586a",
        bbox={"facecolor": "white", "alpha": 0.95, "edgecolor": "none", "pad": 0.3},
    )
axes[-1].set_xlabel("Время, с")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.09, 0.887),
    ncol=3,
    frameon=False,
)
fig.savefig(here / "stages.png", dpi=120)
