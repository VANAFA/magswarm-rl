"""SAC / SAC+HER in Reach, using the team protocol. Run from the repository root.

python scripts/sac_joaco.py configs/sac_reach.yaml --seed 0
python scripts/sac_joaco.py configs/sac_her_reach.yaml --seed 0
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import json
import subprocess
import time
from pathlib import Path
import yaml
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from gymnasium.utils.env_checker import check_env
from magswarm.env import make_env
from magswarm.evaluation import ROOT, CURVES, EVAL_SEEDS, CURVE_FIELDS, evaluate, summarize, write_csv


def build_env(cfg):
    # The nominal comparison must use the default physics, not sandbox.yaml.
    return make_env('reach', **cfg['env'])


def git_info():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


class FixedEvaluation(BaseCallback):
    def __init__(self, env, curve, run, freq):
        super().__init__()
        self.env, self.curve, self.run, self.freq = env, curve, run, freq
        self.best_success = -1.0
        self.eval_seconds = 0.0

    def _on_training_start(self):
        self.start = time.perf_counter()

    def _on_step(self):
        if self.num_timesteps % self.freq:
            return True
        start = time.perf_counter()
        rows = evaluate(self.env, lambda env, obs: self.model.predict(obs, deterministic=True)[0], EVAL_SEEDS)
        self.eval_seconds += time.perf_counter() - start
        row = summarize(rows, self.num_timesteps)
        write_csv(self.curve, [row], CURVE_FIELDS, append=True)
        write_csv(self.run / 'eval_episodes.csv', [dict(pasos_entrenamiento=self.num_timesteps, **r) for r in rows], append=True)
        elapsed = time.perf_counter() - self.start
        write_csv(self.run / 'timing.csv', [{'pasos': self.num_timesteps, 'wall_seconds': elapsed,
                  'eval_seconds': self.eval_seconds, 'train_seconds': elapsed - self.eval_seconds}], append=True)
        if row['exito'] > self.best_success:
            self.best_success = row['exito']
            self.model.save(self.run / 'best_model')
            (self.run / 'best.json').write_text(json.dumps(row, indent=2))
        self.model.save(self.run / 'last_model')
        print(f"[eval] {row['pasos']} | éxito {row['exito']:.1f}% | retorno {row['recompensa_media']:.2f}", flush=True)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--seed', type=int, choices=range(5), default=None)
    p.add_argument('--steps', type=int, default=None, help='Smoke test only if different from 100000')
    p.add_argument('--n-envs', type=int, default=None)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg['task'] != 'reach' or cfg['algo'] not in ('sac', 'sac_her', 'sac_sparse'):
        p.error('Only SAC, SAC+HER and SAC Sparse in Reach are supported')
    her = cfg['algo'] == 'sac_her'
    if cfg.get('physics', {}) or cfg['env'] != ({'task_kwargs': {'sparse': True}} if cfg['algo'] in ('sac_her', 'sac_sparse') else {}):
        p.error('Use the agreed nominal Reach environment (sparse for HER and SAC Sparse)')
    seed = cfg['seed'] if args.seed is None else args.seed
    steps = cfg['total_timesteps'] if args.steps is None else args.steps
    n_envs = cfg['n_envs'] if args.n_envs is None else args.n_envs
    freq = cfg['eval']['freq']
    if freq != 5000 or cfg['eval']['n_episodes'] != 20 or n_envs < 1 or freq % n_envs or steps < freq or steps % freq:
        p.error('Steps must be a positive multiple of 5000; n_envs must divide 5000')
    if cfg['name'] != cfg['algo'] or seed not in range(5):
        p.error('Use the agreed algorithm name and seeds 0–4')
    official = steps == 100000
    name = f"{cfg['name']}_s{seed}" + ('' if official else f'_smoke{steps}')
    run = ROOT / 'runs' / name
    curve = (CURVES if official else run) / f'{name}.csv'
    if run.exists() or curve.exists():
        p.error(f'Existing run or curve: {name}. Archive it before repeating (do not mix runs).')
    torch.set_num_threads(cfg.get('torch_threads', 2))
    env_check = build_env(cfg)
    try:
        check_env(env_check, skip_render_check=True)
    finally:
        env_check.close()
    run.mkdir(parents=True)
    effective = {**cfg, 'seed': seed, 'total_timesteps': steps, 'n_envs': n_envs, 'device': args.device}
    (run / 'config.yaml').write_text(yaml.safe_dump(effective, sort_keys=False))
    (run / 'metadata.json').write_text(json.dumps({**git_info(), 'seed': seed, 'eval_seeds': EVAL_SEEDS,
                                                 'official_budget': official}, indent=2))
    env = make_vec_env(lambda: build_env(cfg), n_envs=n_envs, seed=seed,
                       vec_env_cls=SubprocVecEnv if n_envs > 1 else None, monitor_dir=str(run / 'monitor'))
    eval_env = build_env(cfg)
    try:
        kwargs = dict(cfg['algo_kwargs'])
        if her:
            kwargs.update(replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=cfg['her_kwargs'])
        model = SAC('MultiInputPolicy', env, seed=seed, device=args.device, verbose=1, **kwargs)
        callback = FixedEvaluation(eval_env, curve, run, freq)
        model.learn(total_timesteps=steps, callback=callback)
        # Callback evaluations happen before the optimizer update at that step in SB3.
        # Keep the measured last_model checkpoint intact; save the post-update model separately.
        model.save(run / 'post_train_model')
    finally:
        env.close()
        eval_env.close()


if __name__ == '__main__':
    main()
