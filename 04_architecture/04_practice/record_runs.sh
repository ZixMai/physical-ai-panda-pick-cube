#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash ../../03_intro/05_practice/run.sh "$PWD/record_runs.py" > results/movie.log 2>&1
