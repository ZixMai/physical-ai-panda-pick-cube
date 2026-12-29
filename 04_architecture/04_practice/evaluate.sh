#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash ../../03_intro/05_practice/run.sh "$PWD/evaluate.py" "$@" > "results/$1-eval.log" 2>&1
