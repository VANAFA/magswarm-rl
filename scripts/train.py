"""Train an SB3 agent from a YAML in configs/. Everything lands in runs/<name>/: the config, the commit,
monitor logs, tensorboard, checkpoints and best_model.zip (best mean eval reward so far, with best.json).

    .venv/bin/python scripts/train.py configs/sac_gather_n10.yaml
    .venv/bin/python scripts/watch.py runs/sac_gather_n10      # another terminal: plays the best model so far
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before numpy/torch: one core per sub-process env

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sb3_contrib import TQC
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from magswarm import PhysicsParams
from magswarm.env import make_env

ROOT = Path(__file__).resolve().parent.parent
ALGOS = {"sac": SAC, "td3": TD3, "ppo": PPO, "tqc": TQC}


def build_env(cfg, **overrides):
    """The env a config describes; watch.py builds the same one with a render mode."""
    kwargs = {**cfg.get("env", {}), **overrides}
    return make_env(cfg["task"], physics=PhysicsParams(**cfg.get("physics", {})), **kwargs)


class SaveBestInfo(BaseCallback):
    """Runs right after EvalCallback saves a new best model: writes best.json for the viewer."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        ev = self.parent
        success = float(np.mean(ev._is_success_buffer)) if ev._is_success_buffer else None
        info = {"timesteps": int(self.num_timesteps), "mean_reward": float(ev.best_mean_reward),
                "success_rate": success, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[best] {info}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, help="overrides the config seed (run dir gets a _s<seed> suffix)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    run = ROOT / "runs" / (cfg["name"] + ("" if args.seed is None else f"_s{seed}"))
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, run / "config.yaml")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    (run / "commit.txt").write_text(f"{commit}{' (dirty)' if dirty else ''}\nseed {seed}\n", encoding="utf-8")
    torch.set_num_threads(cfg.get("torch_threads", 4))

    def make():
        return build_env(cfg)

    env = make_vec_env(make, n_envs=cfg.get("n_envs", 8), seed=seed, vec_env_cls=SubprocVecEnv,
                       monitor_dir=str(run / "monitor"))
    ev = cfg.get("eval", {})
    eval_env = make_vec_env(make, n_envs=ev.get("n_envs", 4), seed=seed + 10_000, vec_env_cls=SubprocVecEnv)

    algo = ALGOS[cfg["algo"]]
    model = algo("MultiInputPolicy", env, seed=seed, verbose=1, device="cpu", tensorboard_log=str(run / "tb"),
                 **cfg.get("algo_kwargs", {}))
    n_envs = env.num_envs
    callbacks = [
        EvalCallback(eval_env, best_model_save_path=str(run), log_path=str(run / "eval"),
                     eval_freq=max(ev.get("freq", 25_000) // n_envs, 1), n_eval_episodes=ev.get("n_episodes", 10),
                     deterministic=True, callback_on_new_best=SaveBestInfo(run / "best.json")),
        CheckpointCallback(save_freq=max(250_000 // n_envs, 1), save_path=str(run / "checkpoints")),
    ]
    try:
        model.learn(cfg["total_timesteps"], callback=callbacks, tb_log_name="tb", progress_bar=False)
    except KeyboardInterrupt:
        print("interrupted: saving last model")
    finally:
        model.save(run / "last_model")
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
