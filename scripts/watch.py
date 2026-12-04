"""Play the best model of a run in the pygame window, and swap in the new one as soon as training saves it.

    .venv/bin/python scripts/watch.py runs/sac_gather_paper_n10
    .venv/bin/python scripts/watch.py runs/sac_gather_paper_n10 --n 200   # the paper's swarm size (slow)

The model is checked at the start of every episode; until the first evaluation it plays random actions.
Space pause, N next episode, P dark/paper look, F field map, G field lines, H hud, O goal, Esc quit.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pygame
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ALGOS, build_env  # noqa: E402

TOGGLES = {pygame.K_f: "show_field", pygame.K_g: "show_field_lines", pygame.K_h: "show_hud", pygame.K_o: "show_goal"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--style", default="dark", choices=["dark", "paper"])
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, help="number of robots (default: as in training; needs obs_mode swarm)")
    args = ap.parse_args()

    cfg = yaml.safe_load((args.run / "config.yaml").read_text(encoding="utf-8"))
    extra = {} if args.n is None else {"n_particles": args.n, "n_max": args.n}
    env = build_env(cfg, render_mode="human", render_options={"style": args.style, "show_goal": True}, **extra)
    path = args.run / "best_model.zip"
    model, mtime, label = None, None, "waiting for the first evaluation (random actions)"
    seed, episode, paused = args.seed, 0, False

    while True:
        if path.exists() and path.stat().st_mtime != mtime:
            try:  # training may be writing the file right now: try again next episode
                model = ALGOS[cfg["algo"]].load(path, device="cpu")
                mtime = path.stat().st_mtime
                best = json.loads((args.run / "best.json").read_text(encoding="utf-8")) if (args.run / "best.json").exists() else {}
                sr = best.get("success_rate")
                label = (f"best @ {best.get('timesteps', 0):,} steps | eval R {best.get('mean_reward', float('nan')):.0f}"
                         + (f" | eval success {sr:.0%}" if sr is not None else "") + f" | {best.get('saved_at', '')}")
                print("loaded", label, flush=True)
            except Exception as exc:
                print(f"could not load {path}: {exc}", flush=True)
        obs, _ = env.reset(seed=seed)
        ren = env._renderer
        episode += 1
        ret, done = 0.0, False
        while not done:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    env.close()
                    return
                if ev.type != pygame.KEYDOWN:
                    continue
                if ev.key in TOGGLES:
                    setattr(ren, TOGGLES[ev.key], not getattr(ren, TOGGLES[ev.key]))
                elif ev.key == pygame.K_p:
                    ren.set_style("paper" if ren.style == "dark" else "dark")
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_n:
                    done = True
            pygame.display.set_caption(f"MagSwarm-RL watch | {cfg['name']} | {label} | episode {episode} "
                                       f"| R {ret:.0f}" + (" | PAUSED" if paused else ""))
            if paused:
                env.render()
                continue
            if done:
                break
            action = (model.predict(obs, deterministic=True)[0] if model is not None
                      else env.action_space.sample())
            obs, r, terminated, truncated, info = env.step(np.asarray(action))
            ret += r
            done = terminated or truncated
        print(f"episode {episode}: R {ret:.1f}, success {env.last_info.get('is_success')}, "
              f"inside {env.last_info.get('fraction_inside', float('nan')):.0%}", flush=True)
        seed += 1


if __name__ == "__main__":
    main()
