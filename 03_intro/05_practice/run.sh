#!/bin/bash
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/.cache/mpl" JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
cd upstream
exec ../.venv/bin/python -u "$@"
