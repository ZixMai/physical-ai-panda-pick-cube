#!/bin/bash
set -eu
cd "$(dirname "$0")"
for name in warm_default warm_floor; do
  bash run.sh warm.py "$name" > "$name.log" 2>&1
  cp "../../../03_intro/05_practice/upstream/logs/$name/model_100.pt" "$name.pt"
done
