#!/bin/bash
set -eu
cd "$(dirname "$0")"
for name in num_envs_32 box_target_strong qpos_strong floor_strong; do
  for ((i=0; i<180; i++)); do
    if grep -q 'Обучение завершено' "results/$name.log" 2>/dev/null; then break; fi
    sleep 10
  done
  grep -q 'Обучение завершено' "results/$name.log" || exit 1
  bash evaluate.sh "$name"
done
