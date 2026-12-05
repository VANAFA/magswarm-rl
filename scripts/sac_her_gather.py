"""SAC + HER in Gather (Juntar), with the team protocol of _config/equipo.md. Run from the repository root.

    python scripts/sac_her_gather.py configs/sac_her_gather.yaml --n 3 --seed 0
    python scripts/sac_her_gather.py configs/sac_her_gather.yaml --n 5 --seed 0 --steps 10000   # smoke test

Environment: the nominal Gather of the team (``make_env("gather", n_particles=N)``, N = 3 or 5, as the hand-written
baseline) with the sparse reward HER needs (``-1`` until success, ``0`` on it; same success criterion as the dense
reward). Every 5,000 environment steps the deterministic policy plays the 20 fixed evaluation episodes (seeds
10,000-10,019, ``magswarm.evaluation``) and one row ``pasos,exito,recompensa_media`` goes to
``stages/05_entrenamiento/output/curvas/n<N>/sac_her_gather_s<seed>.csv``. Checkpoints and logs go to
``runs/sac_her_gather_n<N>_s<seed>/`` (not in git).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import dataclasses
import json
import subprocess
import time
from pathlib import Path

import torch
import yaml
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from magswarm import PhysicsParams
from magswarm.env import make_env
from magswarm.evaluation import CURVE_FIELDS, CURVES, EVAL_SEEDS, ROOT, evaluate, summarize, write_csv

NOMINAL_N = (3, 5)


def build_env(cfg, n):
    """The nominal Gather with N robots and the sparse reward; default physics (not sandbox.yaml)."""
    return make_env("gather", n_particles=n, task_kwargs={"sparse": True})


def git_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


class FixedEvaluation(BaseCallback):
    """Every ``freq`` environment steps: the 20 fixed evaluation episodes with the deterministic policy, one row
    in the curve, checkpoints of the last and the best (by success) model."""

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
        write_csv(self.run / "eval_episodes.csv", [dict(pasos_entrenamiento=self.num_timesteps, **r) for r in rows],
                  append=True)
        elapsed = time.perf_counter() - self.start
        write_csv(self.run / "timing.csv", [{"pasos": self.num_timesteps, "wall_seconds": elapsed,
                                              "eval_seconds": self.eval_seconds,
                                              "train_seconds": elapsed - self.eval_seconds}], append=True)
        if row["exito"] > self.best_success:
            self.best_success = row["exito"]
            self.model.save(self.run / "best_model")
            (self.run / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        self.model.save(self.run / "last_model")
        print(f"[eval] {row['pasos']} | éxito {row['exito']:.1f}% | retorno {row['recompensa_media']:.2f}", flush=True)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--n", type=int, choices=NOMINAL_N, required=True, help="robots: 3 or 5, as the baseline")
    p.add_argument("--seed", type=int, choices=range(5), default=None)
    p.add_argument("--steps", type=int, default=None, help="smoke test only if different from 100000")
    p.add_argument("--n-envs", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["task"] != "gather" or cfg["algo"] != "sac_her" or not cfg["name"].startswith("sac_her_gather"):
        p.error("This script trains SAC + HER in Gather only (name sac_her_gather or sac_her_gather_<variant>)")
    if cfg.get("physics") or cfg.get("env"):
        p.error("Use the nominal Gather: N comes from --n, the sparse reward is fixed, physics are the defaults")
    seed = cfg["seed"] if args.seed is None else args.seed
    steps = cfg["total_timesteps"] if args.steps is None else args.steps
    n_envs = cfg["n_envs"] if args.n_envs is None else args.n_envs
    freq = cfg["eval"]["freq"]
    if freq != 5000 or cfg["eval"]["n_episodes"] != 20 or n_envs < 1 or freq % n_envs or steps < freq or steps % freq:
        p.error("Steps must be a positive multiple of 5000; n_envs must divide 5000")
    # only the agreed configuration at the full budget writes to the team's curves; variants stay in runs/
    official = steps == 100000 and cfg["name"] == "sac_her_gather"
    name = f"{cfg['name']}_s{seed}"
    run = ROOT / "runs" / (f"{cfg['name']}_n{args.n}_s{seed}" + ("" if steps == 100000 else f"_smoke{steps}"))
    curve = (CURVES / f"n{args.n}" / f"{name}.csv") if official else run / f"{name}.csv"
    if run.exists() or curve.exists():
        p.error(f"Existing run or curve for N={args.n}, seed {seed}. Archive it before repeating (do not mix runs).")
    torch.set_num_threads(cfg.get("torch_threads", 2))
    env_check = build_env(cfg, args.n)
    try:
        check_env(env_check, skip_render_check=True)
    finally:
        env_check.close()
    run.mkdir(parents=True)
    effective = {**cfg, "seed": seed, "total_timesteps": steps, "n_envs": n_envs, "device": args.device,
                 "n_particles": args.n}
    (run / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    physics = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(PhysicsParams()).items()}
    (run / "metadata.json").write_text(json.dumps({**git_info(), "seed": seed, "n_particles": args.n,
                                                   "eval_seeds": EVAL_SEEDS, "official_budget": official,
                                                   "physics": physics}, indent=2), encoding="utf-8")
    env = make_vec_env(lambda: build_env(cfg, args.n), n_envs=n_envs, seed=seed,
                       vec_env_cls=SubprocVecEnv if n_envs > 1 else None, monitor_dir=str(run / "monitor"))
    eval_env = build_env(cfg, args.n)
    try:
        kwargs = dict(cfg["algo_kwargs"])
        kwargs.update(replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=cfg["her_kwargs"])
        model = SAC("MultiInputPolicy", env, seed=seed, device=args.device, verbose=0, **kwargs)
        model.learn(total_timesteps=steps, callback=FixedEvaluation(eval_env, curve, run, freq))
        # SB3 calls the callback before the gradient update of that step: keep the measured last_model intact
        model.save(run / "post_train_model")
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
