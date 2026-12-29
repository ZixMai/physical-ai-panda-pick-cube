#!/bin/bash
set -eu
cd "$(dirname "$0")"
script=$1
shift
bash ../../../03_intro/05_practice/run.sh "$PWD/$script" "$@"
