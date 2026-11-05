"""Interactive window: drive the two magnetic sources by hand, or watch a baseline / random policy.

    .venv/bin/python scripts/demo.py --task gather --n 20 --kind permanent --style paper

Source 1: WASD move, Q/E strength -/+.   Source 2: arrows move, comma/period strength -/+.
Tab: keyboard -> baseline -> random.   F field map, G field lines, V arrows, M moments, H hud,
P dark/paper look, Space pause, R reset, Esc quit.
"""

import argparse

import numpy as np
import pygame

from magswarm import PhysicsParams
from magswarm.baselines import BASELINES
from magswarm.env import make_env

CONTROLLERS = ["keyboard", "baseline", "random"]
TOGGLES = {pygame.K_f: "show_field", pygame.K_g: "show_field_lines", pygame.K_v: "show_arrows",
           pygame.K_m: "show_moments", pygame.K_h: "show_hud"}


def keyboard_action(keys, u):
    move = lambda l, r, d, up: [keys[r] - keys[l], keys[up] - keys[d]]
    for k, (minus, plus) in enumerate([(pygame.K_q, pygame.K_e), (pygame.K_COMMA, pygame.K_PERIOD)]):
        u[k] = np.clip(u[k] + 0.04 * (keys[plus] - keys[minus]), -1.0, 1.0)
    return np.array([*move(pygame.K_a, pygame.K_d, pygame.K_s, pygame.K_w), u[0],
                     *move(pygame.K_LEFT, pygame.K_RIGHT, pygame.K_DOWN, pygame.K_UP), u[1]], dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(BASELINES), default="gather")
    ap.add_argument("--n", type=int, default=None, help="number of particles (default: 1 reach, 10 gather)")
    ap.add_argument("--kind", choices=["soft", "permanent"], default="soft")
    ap.add_argument("--style", choices=["dark", "paper"], default="dark")
    ap.add_argument("--controller", choices=CONTROLLERS, default="keyboard")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    kwargs = {} if args.n is None else {"n_particles": args.n}
    env = make_env(args.task, physics=PhysicsParams(particle_kind=args.kind), max_steps=args.max_steps,
                   render_mode="human", render_options={"style": args.style}, **kwargs)
    seed = args.seed
    env.reset(seed=seed)
    ren = env._renderer
    controller = args.controller
    u = [1.0, -1.0]
    paused = False
    rng = np.random.default_rng(seed)

    while True:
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
            elif ev.key == pygame.K_TAB:
                controller = CONTROLLERS[(CONTROLLERS.index(controller) + 1) % len(CONTROLLERS)]
            elif ev.key == pygame.K_SPACE:
                paused = not paused
            elif ev.key == pygame.K_r:
                seed += 1
                env.reset(seed=seed)
        pygame.display.set_caption(f"MagSwarm-RL  |  {args.task}  |  {args.kind}  |  {controller}"
                                   + ("  |  PAUSED" if paused else ""))
        if paused:
            env.render()
            continue
        if controller == "keyboard":
            action = keyboard_action(pygame.key.get_pressed(), u)
        elif controller == "baseline":
            action = BASELINES[args.task](env)
        else:
            action = rng.uniform(-1, 1, size=6)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            seed += 1
            env.reset(seed=seed)


if __name__ == "__main__":
    main()
