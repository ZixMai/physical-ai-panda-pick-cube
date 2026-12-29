"""Запуск исходного train.py с воспроизводимой инициализацией на CPU."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import train

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--weight', nargs=2, metavar=('TERM', 'VALUE'))
    local, sys.argv[1:] = parser.parse_known_args()
    args = train.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if local.weight:
        term, value = local.weight
        original = train.apply_mjx_overrides_to_playground_cfg

        def configure(env_cfg):
            original(env_cfg)
            scales = env_cfg.reward_config.scales
            print(f'{term}: {scales[term]} -> {value}')
            scales[term] = float(value)
            return env_cfg

        train.apply_mjx_overrides_to_playground_cfg = configure
    train.main()
