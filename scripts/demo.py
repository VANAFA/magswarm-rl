"""Interactive window: the two magnets are fixed under the table; spin them by hand, or watch a baseline.

    .venv/bin/python scripts/demo.py                      # reads configs/sandbox.yaml
    .venv/bin/python scripts/demo.py --config other.yaml --controller baseline

Every tunable value lives in the YAML. Edit it and press R: it reloads without closing the window.

Magnet 1: WASD roll direction for the robots above it, Q/E spin about the vertical, Z/X strength -/+.
Magnet 2: arrows roll direction, comma/period spin about the vertical, [ / ] strength -/+.
1..9, 0: spin speed 10%..100% (slow = robots get dragged onto the magnet, fast = they roll).
Tab: keyboard -> baseline -> random.   F field map, G field lines, V arrows, M moments, H hud,
O goal, P dark/paper look, Space pause, R reload the YAML and restart, N new random layout, Esc quit.
"""

import argparse
from pathlib import Path

import numpy as np
import pygame
import yaml

from magswarm import PhysicsParams
from magswarm.baselines import BASELINES
from magswarm.env import make_env

CONTROLLERS = ["keyboard", "baseline", "random"]
TOGGLES = {pygame.K_f: "show_field", pygame.K_g: "show_field_lines", pygame.K_v: "show_arrows",
           pygame.K_m: "show_moments", pygame.K_h: "show_hud", pygame.K_o: "show_goal"}
KEYS = [  # (left, right, down, up, spin -, spin +, weaker, stronger) per magnet
    (pygame.K_a, pygame.K_d, pygame.K_s, pygame.K_w, pygame.K_q, pygame.K_e, pygame.K_z, pygame.K_x),
    (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_DOWN, pygame.K_UP, pygame.K_COMMA, pygame.K_PERIOD,
     pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET),
]


def keyboard_action(keys, strength, rate):
    """Right above a magnet the field turns opposite to it, so rolling along d needs the shaft along
    (d_y, -d_x): W spins magnet 1 about +x and the robots above it roll towards +y."""
    action = []
    for k, (l, r, dn, up, sm, sp, wk, st) in enumerate(KEYS):
        d = np.array([keys[r] - keys[l], keys[up] - keys[dn]], dtype=float)
        w = np.array([d[1], -d[0], keys[sp] - keys[sm]], dtype=float)
        if np.linalg.norm(w) > 0:
            w *= rate / np.linalg.norm(w)
        strength[k] = float(np.clip(strength[k] + 0.03 * (keys[st] - keys[wk]), 0.0, 1.0))
        action += [*w, 2 * strength[k] - 1]
    return np.array(action)


def load(path):
    """Build an env from the sandbox YAML; an unknown key in ``physics`` raises a TypeError naming it."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    scene = cfg["scene"]
    env = make_env(scene["task"], physics=PhysicsParams(**cfg["physics"]), n_particles=scene["n_particles"],
                   max_steps=10**9, terminate_on_success=scene["show_goal"], render_mode="human",
                   render_options={"style": scene["style"], "show_goal": scene["show_goal"]})
    return env, scene


def restart(env, scene, seed):
    sizes = np.random.default_rng(seed).choice(scene["particle_sizes"], scene["n_particles"])
    env.reset(seed=seed, options={"particle_size": sizes, "source_dir": scene["source_dir"],
                                  "source_u": scene["source_u"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=Path(__file__).resolve().parent.parent / "configs" / "sandbox.yaml")
    ap.add_argument("--controller", choices=CONTROLLERS, default="keyboard")
    args = ap.parse_args()

    env, scene = load(args.config)
    seed = scene["seed"]
    restart(env, scene, seed)
    ren = env._renderer
    controller, paused, rate = args.controller, False, 1.0
    strength = [float(u) for u in scene["source_u"]]
    rng = np.random.default_rng(seed)
    error = ""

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
                try:  # a typo in the YAML must not kill the window
                    new_env, new_scene = load(args.config)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"{args.config}: {error}")
                    continue
                new_env._renderer = ren  # keep the same window
                env, scene, seed, error = new_env, new_scene, new_scene["seed"], ""
                ren.set_style(scene["style"])
                ren.show_goal = scene["show_goal"]
                strength = [float(u) for u in scene["source_u"]]
                restart(env, scene, seed)
            elif ev.key == pygame.K_n:
                seed += 1
                restart(env, scene, seed)
            elif pygame.K_0 <= ev.key <= pygame.K_9:
                rate = (ev.key - pygame.K_0 or 10) / 10
        pygame.display.set_caption(
            f"MagSwarm-RL  |  {controller}  |  spin {rate:.0%}  |  seed {seed}"
            + ("  |  PAUSED" if paused else "") + (f"  |  YAML ERROR: {error}" if error else ""))
        if paused:
            env.render()
            continue
        if controller == "keyboard":
            action = keyboard_action(pygame.key.get_pressed(), strength, rate)
        elif controller == "baseline":
            action = BASELINES[scene["task"]](env)
        else:
            action = rng.uniform(-1, 1, size=env.action_space.shape)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            seed += 1
            restart(env, scene, seed)


if __name__ == "__main__":
    main()
