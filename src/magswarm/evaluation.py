"""Shared evaluation for the agreed MagSwarm protocol (no training in this module)."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CURVES = ROOT / 'stages/05_entrenamiento/output/curvas'
EVAL_SEEDS = tuple(range(10000, 10020))
FINAL_SEEDS = tuple(range(1000, 1100))
CURVE_FIELDS = ('pasos', 'exito', 'recompensa_media')


def baseline_seeds(k):
    return tuple(range(10000 + 20*k, 10020 + 20*k))


def evaluate_episode(env, policy, seed, trace=False):
    """Policy receives env and obs, returns a bounded action. Success is info, not reward."""
    obs, info = env.reset(seed=int(seed))
    total = energy = smoothness = 0.0
    previous = np.zeros(env.action_space.shape)
    steps = 0
    success_step = 0 if info['is_success'] else None
    history = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.asarray(policy(env, obs), dtype=np.float32)
        if not env.action_space.contains(action):
            raise ValueError(f'Invalid action: {action}')
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += float(reward)
        energy += float(info['energy'])
        smoothness += float(np.sum((action - previous)**2))
        previous = action.copy()
        if info['is_success'] and success_step is None:
            success_step = steps
        if trace:
            history.append({'paso': steps, 'retorno_acumulado': total, 'exito': int(info['is_success']),
                            **{k: float(info[k]) for k in ('distance', 'fraction_inside', 'centroid_distance', 'spread') if k in info}})
    result = {'seed': int(seed), 'exito': int(success_step is not None), 'retorno': total,
              'pasos': steps, 'pasos_hasta_exito': success_step, 'energia_media': energy / steps,
              'suavidad_media': smoothness / steps, 'terminated': int(terminated), 'truncated': int(truncated)}
    result.update({k: float(info[k]) for k in ('distance', 'fraction_inside', 'centroid_distance', 'spread') if k in info})
    if "fraction_inside" in info:
        result["todos_dentro_final"] = int(info["fraction_inside"] == 1.0)
    return result, history


def evaluate(env, policy, seeds=EVAL_SEEDS):
    return [evaluate_episode(env, policy, seed)[0] for seed in seeds]


def summarize(rows, steps):
    if not rows:
        raise ValueError('No evaluation episodes')
    return {'pasos': int(steps), 'exito': 100.0 * float(np.mean([r['exito'] for r in rows])),
            'recompensa_media': float(np.mean([r['retorno'] for r in rows]))}


def write_csv(path, rows, fields=None, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        raise ValueError('No rows to write')
    header = not append or not path.exists() or path.stat().st_size == 0
    with path.open('a' if append else 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)
