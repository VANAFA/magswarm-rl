"""Baseline comparison, reward validation and independent final checkpoint evaluation."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import yaml
from magswarm.env import make_env
from magswarm.physics import PhysicsParams
from magswarm.baselines import BASELINES
from magswarm.evaluation import (ROOT, CURVES, CURVE_FIELDS, FINAL_SEEDS, baseline_seeds,
                                 evaluate, evaluate_episode, summarize, write_csv)

TASK_OUT = ROOT / 'stages/04_tareas_recompensas/output'
EVAL_OUT = ROOT / 'stages/06_evaluacion/output'


def provenance():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def baseline(env, obs):
    return BASELINES[env.task.name](env)


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda env, obs: rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)


def plot_traces(name):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for label in ('baseline', 'random'):
        with (TASK_OUT / f'{name}_{label}_trace.csv').open() as f:
            rows = list(csv.DictReader(f))
        x = [int(r['paso']) for r in rows]
        axes[0].plot(x, [float(r['retorno_acumulado']) for r in rows], label=label)
        metric = 'distance' if 'distance' in rows[0] else 'fraction_inside'
        axes[1].plot(x, [float(r[metric]) for r in rows], label=label)
    axes[0].set_ylabel('Retorno acumulado')
    axes[1].set_ylabel('Distancia (mm)' if metric == 'distance' else 'Fracción dentro')
    axes[1].set_xlabel('Pasos del entorno')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.25)
    fig.suptitle(f'{name}: semilla 10000 (ejemplo, no agregado)')
    fig.tight_layout()
    fig.savefig(TASK_OUT / f'{name}_reward_check.png', dpi=150)
    plt.close(fig)


def baseline_suite(args):
    cases = [('reach', None, 'baseline'), ('gather', 3, 'baseline_gather_n3'), ('gather', 5, 'baseline_gather_n5')]
    for task, n, name in cases:
        if args.case != 'all' and args.case != (task if n is None else f'gather{n}'):
            continue
        env = make_env(task, **({'n_particles': n} if n else {}))
        try:
            for k in args.batches:
                seeds = baseline_seeds(k)
                metadata = {**provenance(), 'task': task, 'n_particles': env.n_particles, 'seeds': seeds, 'config': 'make_env defaults'}
                rows = evaluate(env, baseline, seeds)
                row = summarize(rows, 0)
                # n3/n5 directories avoid collisions while preserving <algo>_gather_s<k> schema.
                folder = CURVES if n is None else CURVES / f'n{n}'
                stem = 'baseline' if n is None else 'baseline_gather'
                write_csv(folder / f'{stem}_s{k}.csv', [row], CURVE_FIELDS)
                write_csv(TASK_OUT / f'{name}_s{k}_episodes.csv', rows)
                random_rows = [evaluate_episode(env, random_policy(seed), seed)[0] for seed in seeds]
                write_csv(TASK_OUT / f'{name}_random_s{k}_episodes.csv', random_rows)
                wins = np.mean([a['retorno'] > b['retorno'] for a, b in zip(rows, random_rows)])
                write_csv(TASK_OUT / f'{name}_s{k}_reward_check.csv', [dict(tanda=k, pares=len(rows),
                          baseline_supera_random_pct=100*float(wins), pasa_gate_95=bool(wins >= .95))])
                (TASK_OUT / f'{name}_s{k}_metadata.json').write_text(json.dumps(metadata, indent=2))
                print(name, k, row, f'baseline > random: {wins:.0%}', flush=True)
                if k == 0:
                    for label, policy in [('baseline', baseline), ('random', random_policy(seeds[0]))]:
                        _, trace = evaluate_episode(env, policy, seeds[0], trace=True)
                        write_csv(TASK_OUT / f'{name}_{label}_trace.csv', trace)
                    plot_traces(name)
        finally:
            env.close()


def final_suite(args):
    cfg = yaml.safe_load(args.config.read_text()) if args.config else None
    env_kwargs = dict(cfg.get('env', {})) if cfg else {}
    if args.n is not None:
        env_kwargs['n_particles'] = args.n
    if cfg and cfg['task'] != args.task:
        raise ValueError('Task must match the checkpoint config')
    physics_kwargs = dict(cfg.get('physics', {})) if cfg else {}
    if args.friction is not None:
        physics_kwargs['friction'] = args.friction
    env = make_env(args.task, physics=PhysicsParams(**physics_kwargs), **env_kwargs)
    try:
        if args.model:
            from stable_baselines3 import SAC, PPO, TD3
            model = {'sac': SAC, 'ppo': PPO, 'td3': TD3}[args.algo].load(args.model, env=env, device='cpu')
            policy = lambda env, obs: model.predict(obs, deterministic=True)[0]
        else:
            policy = baseline
        target = EVAL_OUT / args.label
        if target.exists():
            raise FileExistsError(f"Choose a new label: {target}")
        rows = evaluate(env, policy, FINAL_SEEDS)
        write_csv(target / 'episodes.csv', rows)
        write_csv(target / 'summary.csv', [summarize(rows, 0 if not args.model else args.steps)], CURVE_FIELDS)
        (target / 'metadata.json').write_text(json.dumps({**provenance(), 'task': args.task, 'n_particles': env.n_particles,
            'seeds': FINAL_SEEDS, 'model': str(args.model) if args.model else None,
            'algorithm': args.algo if args.model else 'baseline', 'config': cfg, 'env_overrides': env_kwargs, 'physics_overrides': physics_kwargs}, indent=2))
        print(summarize(rows, 0 if not args.model else args.steps))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    b = sub.add_parser('baseline')
    b.add_argument('--case', choices=['all', 'reach', 'gather3', 'gather5'], default='all')
    b.add_argument('--batches', nargs='+', type=int, choices=range(5), default=list(range(5)))
    f = sub.add_parser('final')
    f.add_argument('--task', choices=['reach', 'gather'], required=True)
    f.add_argument('--n', type=int)
    f.add_argument('--friction', type=float, default=None)
    f.add_argument('--model', type=Path)
    f.add_argument('--algo', choices=['sac', 'ppo', 'td3'], default='sac')
    f.add_argument('--config', type=Path)
    f.add_argument('--steps', type=int, default=100000)
    f.add_argument('--label', required=True, help='Unique result folder name')
    args = p.parse_args()
    if args.mode == 'baseline':
        baseline_suite(args)
    else:
        if args.model and not args.config:
            p.error('Specify the exact training config with --config')
        final_suite(args)


if __name__ == '__main__':
    main()
