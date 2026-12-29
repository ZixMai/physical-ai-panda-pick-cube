#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash experiment.sh num_envs_32 --num_envs 32
bash experiment.sh box_target_strong --num_envs 64 --weight box_target 40
bash experiment.sh qpos_strong --num_envs 64 --weight robot_target_qpos 30
bash experiment.sh floor_strong --num_envs 64 --weight no_floor_collision 2.5
