#!/bin/bash
set -eu
cd "$(dirname "$0")"
name=$1
shift
base="$PWD/../../03_intro/05_practice"
mkdir -p results
if [ -e "$base/upstream/logs/$name" ]; then echo "Выберите новое имя опыта"; exit 1; fi
bash "$base/run.sh" "$PWD/train_local.py" --device cpu --seed 1 --max_iters 1001 --save_interval 250 --exp_name "$name" "$@" > "results/$name.log" 2>&1
