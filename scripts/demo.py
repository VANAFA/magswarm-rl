"""Interactive window: drive the paper's actuator by hand, or watch a baseline.

    .venv/bin/python scripts/demo.py                      # reads configs/sandbox.yaml
    .venv/bin/python scripts/demo.py --config other.yaml --controller baseline

Every tunable value lives in the YAML. Edit it and press R: it reloads without closing the window.

The two magnets ride one bar under the workspace (Yang et al. 2024). WASD or arrows: move the stage.
X / Z: magnets closer (stronger field) / farther. E / Q: motor set point +1.5 / -1.5 Hz (clockwise, as in the
paper), C: stop the motor, 1..9, 0: set point 1.5..15 Hz. The motor and the stage take time to get there.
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


def keyboard_action(keys, freq):
    """Action from the held keys; ``freq`` is the motor set point as a fraction of 15 Hz, changed by key presses."""
    vx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
    vy = (keys[pygame.K_w] or keys[pygame.K_UP]) - (keys[pygame.K_s] or keys[pygame.K_DOWN])
    return np.array([2.0 * freq - 1.0, vx, vy, keys[pygame.K_x] - keys[pygame.K_z]], dtype=float)


def load(path):
    """Build an env from the sandbox YAML; an unknown key in ``physics`` raises a TypeError naming it."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    scene = cfg["scene"]
    env = make_env(scene["task"], physics=PhysicsParams(**cfg["physics"]), n_particles=scene["n_particles"],
                   max_steps=10**9, terminate_on_success=scene["show_goal"], render_mode="human",
                   magnetization_angle=scene["magnetization_angle"],
                   render_options={"style": scene["style"], "show_goal": scene["show_goal"]})
    return env, scene


def restart(env, scene, seed):
    env.reset(seed=seed, options={"rig_gap": scene["rig_gap"], "rig_freq": scene["rig_freq"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=Path(__file__).resolve().parent.parent / "configs" / "sandbox.yaml")
    ap.add_argument("--controller", choices=CONTROLLERS, default="keyboard")
    args = ap.parse_args()

    env, scene = load(args.config)
    seed = scene["seed"]
    restart(env, scene, seed)
    ren = env._renderer
    controller, paused = args.controller, False
    freq = scene["rig_freq"] / env.physics.freq_max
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
                freq = scene["rig_freq"] / env.physics.freq_max
                restart(env, scene, seed)
            elif ev.key == pygame.K_n:
                seed += 1
                restart(env, scene, seed)
            elif ev.key in (pygame.K_q, pygame.K_e):
                freq = float(np.clip(freq + (0.1 if ev.key == pygame.K_e else -0.1), 0.0, 1.0))
            elif ev.key == pygame.K_c:
                freq = 0.0
            elif pygame.K_0 <= ev.key <= pygame.K_9:
                freq = (ev.key - pygame.K_0 or 10) / 10
        pygame.display.set_caption(
            f"MagSwarm-RL  |  {controller}  |  motor set point {freq * env.physics.freq_max:.1f} Hz  |  seed {seed}"
            + ("  |  PAUSED" if paused else "") + (f"  |  YAML ERROR: {error}" if error else ""))
        if paused:
            env.render()
            continue
        if controller == "keyboard":
            action = keyboard_action(pygame.key.get_pressed(), freq)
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
