#!/bin/bash
set -eu
cd "$(dirname "$0")"
for name in "$@"; do
  bash ../../../03_intro/05_practice/run.sh inference.py --device cpu --episodes 10 \
    --seed 42 --checkpoint "$PWD/$name.pt" --record "$PWD/$name.mp4" > "$name-inference.log" 2>&1
done
