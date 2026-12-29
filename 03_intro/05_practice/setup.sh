#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -d upstream ]; then
  git clone https://github.com/novikov-denis/ap-physicalai-1.git upstream
  git -C upstream checkout 6a577efbcc34d1cff3d4ecd01142e082cfa355b3
fi
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python -r requirements.lock
assets=.venv/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie
if [ ! -d "$assets/franka_emika_panda" ]; then
  git init "$assets"
  git -C "$assets" sparse-checkout set franka_emika_panda
  git -C "$assets" remote add origin https://github.com/deepmind/mujoco_menagerie.git
  git -C "$assets" config remote.origin.promisor true
  git -C "$assets" config remote.origin.partialclonefilter blob:none
  git -C "$assets" fetch --filter=blob:none --depth=1 origin 1b86ece576591213e2b666ebf59508454200ca97
  git -C "$assets" checkout --detach FETCH_HEAD
fi
