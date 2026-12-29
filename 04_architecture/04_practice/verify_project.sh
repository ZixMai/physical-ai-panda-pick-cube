#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p movies results
for name in baseline_full floor_strong; do
  bash ../../03_intro/05_practice/run.sh inference.py --device cpu \
    --checkpoint "logs/$name/model_1000.pt" --seed 42 --episodes 10 \
    --record "$PWD/movies/$name-original.mp4" > "results/$name-original.log" 2>&1
done
