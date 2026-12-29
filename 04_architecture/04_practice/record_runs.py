"""Запись эпизодов всех конфигураций с одной камерой и одинаковыми стартами."""
from pathlib import Path
import sys
import torch
import mujoco

home = Path(__file__).resolve().parent
sys.path.insert(0, str(home / '../../03_intro/05_practice'))
import record

record.OUT = home / "movies"
record.OUT.mkdir(exist_ok=True)
with mujoco.Renderer(record.env.mj_model, height=480, width=640) as record.renderer:
    for name in ('baseline_full', 'num_envs_32', 'box_target_strong', 'qpos_strong', 'floor_strong'):
        torch.manual_seed(42)
        model = Path('logs') / name / 'model_1000.pt'
        runner = record.sim.build_runner(str(model), 'cpu')
        record.run(runner.get_inference_policy(device='cpu'), name, 10)
