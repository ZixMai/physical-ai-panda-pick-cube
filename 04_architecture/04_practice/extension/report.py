"""Объединение всех диагностических CSV и проверка порогов без симулятора."""

import csv
import hashlib
import re
from pathlib import Path
from statistics import mean, median

here = Path(__file__).resolve().parent
models = ("imitated", "warm_default", "warm_floor")
parts = {"course": (42, 10), "holdout": (1000, 100), "test": (2000, 100)}


def gather():
    rows = []
    for path in sorted(here.glob("*.csv")):
        if path.stem in ("episodes", "scores", "stages"):
            continue
        with path.open() as f:
            for r in csv.DictReader(f):
                rows.append(dict(run=path.stem, **r))
    path = here / "episodes.csv"
    if path.exists():
        updated = {r["run"] for r in rows}
        with path.open() as f:
            rows.extend(r for r in csv.DictReader(f) if r["run"] not in updated)
    rows.sort(key=lambda r: (r["run"], int(r["seed"])))
    write("episodes", rows)
    return rows


def write(name, rows):
    with (here / (name + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def summarize(rows):
    results = []
    for run in sorted({r["run"] for r in rows}):
        group = [r for r in rows if r["run"] == run]
        seeds = [int(r["seed"]) for r in group]
        assert len(set(seeds)) == len(seeds)
        for r in group:
            assert int(r["success"]) == (float(r["distance_m"]) < 0.05)
            assert int(r["grasp"]) == (float(r["peak_z"]) > 0.2)
        err = [float(r["distance_m"]) * 1000 for r in group]
        result = {
            "run": run,
            "n": len(group),
            "reached": sum(int(r["reached"]) for r in group),
            "grasp": sum(int(r["grasp"]) for r in group),
            "success": sum(int(r["success"]) for r in group),
            "mean_mm": round(mean(err), 2),
            "median_mm": round(median(err), 2),
            "avg_reward": round(mean(float(r["reward"]) for r in group), 2),
        }
        results.append(result)
    write("scores", results)
    for model in models:
        for part, (start, count) in parts.items():
            group = [r for r in rows if r["run"] == model + "_" + part]
            assert [int(r["seed"]) for r in group] == list(range(start, start + count))
        log = (here / (model + "-inference.log")).read_text()
        match = re.search(r"success rate = (\d+)/10", log)
        course = next(x for x in results if x["run"] == model + "_course")
        assert int(match[1]) == course["success"]
    print(len(results), "series,", len(rows), "episodes")


if __name__ == "__main__":
    summarize(gather())
    for name in (*models, "waypoints", "clone"):
        print(name, hashlib.sha256((here / (name + ".pt")).read_bytes()).hexdigest())
