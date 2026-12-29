"""Сводка и график на основе сохранённых логов и независимых эпизодов."""
import csv
from pathlib import Path
import re
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = root / 'results'
names = ['baseline_full', 'num_envs_32', 'box_target_strong', 'qpos_strong', 'floor_strong']


def episodes(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def read_run(name):
    log = (data / f'{name}.log').read_text()
    seconds = int(re.search(r'Обучение завершено за (\d+)', log)[1])
    curve = {}
    for part in log.split('Learning iteration ')[1:]:
        item = re.search(r'Mean reward:\s*([-\d.]+)', part)
        if item:
            curve[int(part.split('/')[0])] = float(item[1])
    assert max(curve) == 1000
    rows = episodes(data / f'{name}.csv')
    assert [r['seed'] for r in rows] == list(range(42, 52))
    assert all(r['success'] == (r['distance_m'] < .05) for r in rows)
    assert all(r['grasp'] == (r['max_z_m'] > .2) for r in rows)
    movie_csv = root / 'movies' / f'{name}.csv'
    if movie_csv.is_file():
        for a,b in zip(rows, episodes(movie_csv), strict=True):
            for key, value in a.items():
                tol = 1e-7 if key in {"max_z_m", "displacement_m"} else 0
                assert abs(value - b[key]) <= tol, (name,key,value,b[key])
    def avg(key):
        return round(mean(r[key] for r in rows), 5)
    result = dict(name=name, train=curve[1000], last50=round(mean(curve[i] for i in range(951,1001)),2),
                  seconds=seconds, successes=int(sum(r['success'] for r in rows)),
                  grasps=int(sum(r['grasp'] for r in rows)), eval_reward=avg('reward'),
                  error_m=avg('distance_m'), displacement_m=avg('displacement_m'),
                  highest_m=round(max(r['max_z_m'] for r in rows), 5), travel_rad=avg('arm_travel_rad'))
    return result, curve


def main():
    stats, curves = zip(*(read_run(name) for name in names))
    for file, rows in [('summary.csv', stats), ('curves.csv', [
            {'iteration': i, **{k: c.get(i, '') for k, c in zip(names, curves)}}
            for i in range(1001)])]:
        with (data / file).open('w', newline='') as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows)
    fig, grid = plt.subplots(2, 3, figsize=(12.7, 6.7), layout='constrained')
    for ax, name, curve in zip(grid.flat, names, curves):
        x, y = list(curve), list(curve.values())
        ax.plot(x, y, color='#c2d4eb', lw=.9)
        ax.plot(x[24:], [mean(y[i-24:i+1]) for i in range(24,len(y))], color='#005a9e', lw=2)
        ax.set_title(f'{name}   ·   {y[-1]:.2f}', loc='left', fontsize=11, weight='bold')
        ax.set(xlabel='Итерация', ylabel='Средняя награда', xlim=(0,1000), ylim=(0,max(y)*1.1))
        ax.grid(axis='y', alpha=.23)
    ax = grid.flat[-1]
    ax.axis('off')
    ax.text(.04,.88,'Доставка куба', fontsize=15, weight='bold')
    ax.text(.04,.7,'0 из 10' if not any(r['successes'] for r in stats) else 'см. summary.csv', fontsize=22, color='#a14422')
    ax.text(.04,.08,'Для каждой из пяти политик.\nЕдиный порог ошибки < 5 см.\n\nСветлая линия — журнал PPO.\nСиняя — среднее за 25 точек.\nШкалы награды различаются.', fontsize=11, linespacing=1.5)
    fig.suptitle('PandaPickCube   /   Обучение и независимая проверка', fontsize=17, weight='bold')
    fig.savefig(root / 'curves.png', dpi=140)


if __name__ == '__main__':
    main()
