"""Side-by-side demo of the three robot types of Yang et al. 2024 under the same field program.

    .venv/bin/python scripts/robot_types.py                 # window; keys 1-4 pick the scenario
    .venv/bin/python scripts/robot_types.py --save          # writes one gif per scenario, no window

Each panel is its own simulation with identical robots, start and magnet program; only the
magnetization angle differs: 0 deg head-to-tail (HT), 45 deg slipped (SC), 90 deg face-to-face (FF).
Keys: 1-4 scenario, R restart, Space pause, P dark/paper look, Esc quit.
"""

import argparse
from pathlib import Path

import numpy as np
import pygame

from magswarm import PhysicsParams
from magswarm.env import make_env
from magswarm.physics import rotation_matrices, touching_pairs

TYPES = [(0, "HT 0° cabeza-cola"), (45, "SC 45° escalonado"), (90, "FF 90° cara a cara")]
PANEL, MARGIN, HEADER, FOOTER = 380, 8, 58, 64


def flat(headings):
    return rotation_matrices(np.outer(headings, [0.0, 0.0, 1.0]))


# A 4 h table makes the robots twice as big on screen as the default 6 h one.
ONE_MAGNET = PhysicsParams(table_size=4.0, source_positions=((2.0, 2.0), (4.0, 2.0)))  # magnet 2 stays off
EDGES = PhysicsParams(table_size=4.0, source_positions=((0.0, 2.0), (4.0, 2.0)))  # flat field in the middle


def shuttle(rate):
    """Magnet 1 spins about +x then -x (10 steps each): robots above it roll back and forth along y."""
    return lambda t: np.array([rate(t) * (1 if (t // 10) % 2 == 0 else -1), 0, 0, 1, 0, 0, 0, -1])


def row(n=5):
    x = 2.0 + 0.26 * (np.arange(n) - (n - 1) / 2)
    return dict(particle_pos=np.stack([x, np.full(n, 2.0)], -1), particle_rot=flat(np.zeros(n)),
                source_dir=[[0, 0, 1], [0, 0, 1]], source_u=[1, 0])


def grid(n_side=4, spacing=0.25):
    g = (np.arange(n_side) - (n_side - 1) / 2) * spacing
    pos = 2.0 + np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    pos += np.random.default_rng(1).normal(0, 0.01, pos.shape)
    heading = np.random.default_rng(2).uniform(0, 2 * np.pi, len(pos))
    return dict(particle_pos=pos, particle_rot=flat(heading), source_dir=[[1, 0, 0], [1, 0, 0]], source_u=[0.3, 0.3])


# Both magnets static along +x, u = 0.3, at the table edges: between them the field is horizontal along x
# and its gradient vanishes, so the robots align without being dragged away.
ALIGN = np.array([0, 0, 0, -0.4, 0, 0, 0, -0.4])


def spin_up(t):
    """Static assembly for 150 steps, then both magnets spin about z, faster and faster."""
    if t < 150:
        return ALIGN
    rate = min(1.0, 0.05 + 0.95 * (t - 150) / 300)
    return np.array([0, 0, rate, 0.2, 0, 0, rate, 0.2])


SCENARIOS = {
    "rodar": dict(physics=ONE_MAGNET, steps=200, setup=row, program=shuttle(lambda t: 0.5), metric="path",
                  text="El imán 1 gira sobre x (50 %), cambiando de sentido: los robots ruedan ida y vuelta. "
                       "FF rueda como un tronco; HT da vueltas de punta y se para (pivotea)."),
    "frecuencia": dict(physics=ONE_MAGNET, steps=360, setup=row, program=shuttle(lambda t: 0.15 + 0.85 * t / 360), metric="sync",
                       text="Igual, pero el giro sube de 15 % a 100 %. HT pierde el campo primero: girar de punta "
                            "cuesta 4 veces más que rodar como tronco."),
    "ensamble": dict(physics=EDGES, steps=300, setup=grid, program=lambda t: ALIGN, metric="chains",
                     text="Campo débil y horizontal entre los imanes, sin gradiente: se arman solos. "
                          "HT forma trenes punta con punta, FF pilas cara a cara, SC tejas escalonadas."),
    "giro": dict(physics=EDGES, steps=450, setup=grid, program=spin_up, metric="chains",
                 text="Primero se ensamblan; después los dos imanes giran sobre z cada vez más rápido. "
                      "Las cadenas giran con el campo hasta que se rompen."),
}


class Comparison:
    def __init__(self, name, style):
        self.name, self.cfg = name, SCENARIOS[name]
        opts = dict(table_px=PANEL, margin=MARGIN, show_hud=False, show_goal=False, style=style,
                    field_resolution=64)
        setup = self.cfg["setup"]()
        self.envs = [make_env("gather", physics=self.cfg["physics"], n_particles=len(setup["particle_pos"]),
                              max_steps=10**9,
                              terminate_on_success=False, render_mode="rgb_array", render_options=opts)
                     for _ in TYPES]
        for env, (alpha, _) in zip(self.envs, TYPES):
            env.reset(seed=0, options={**setup, "magnetization_angle": alpha})
        self.t, self.start = 0, [e.state.particle_pos.copy() for e in self.envs]
        self.path = np.zeros(len(TYPES))
        self.sync = np.zeros(len(TYPES))

    def step(self):
        action = self.cfg["program"](self.t)
        for k, env in enumerate(self.envs):
            pos0, rot0 = env.state.particle_pos.copy(), env.state.particle_rot.copy()
            env.step(action)
            self.path[k] += np.mean(np.linalg.norm(env.state.particle_pos - pos0, axis=1))
            # how much of the magnet's turn each robot followed this step
            rel = np.einsum("nij,nkj->nik", env.state.particle_rot, rot0)
            turned = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1))
            field = np.linalg.norm(env.state.source_omega[0]) * env.physics.control_dt
            if field > 1e-6:
                self.sync[k] = 0.8 * self.sync[k] + 0.2 * np.mean(np.minimum(turned / field, 1.0))
        self.t += 1

    def metric(self, k):
        env = self.envs[k]
        kind = self.cfg["metric"]
        if kind == "path":
            return f"recorrido medio: {self.path[k]:.2f} h"
        if kind == "sync":
            rate = np.linalg.norm(env.state.source_omega[0]) / env.physics.omega_max
            return f"giro {rate:.0%}  ·  sigue al campo: {self.sync[k]:.0%}"
        i, j = touching_pairs(env.state, env.physics)
        n = env.state.n_particles
        parent = list(range(n))

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in zip(i, j):
            parent[root(a)] = root(b)
        sizes = np.bincount([root(a) for a in range(n)])
        sizes = sizes[sizes > 1]
        biggest = int(sizes.max()) if len(sizes) else 1
        return f"grupos: {len(sizes)}  ·  el más grande: {biggest}  ·  sueltos: {n - int(sizes.sum())}"

    def draw(self, surface, fonts):
        big, small = fonts
        bg = (16, 18, 24) if self.envs[0]._renderer is None or self.envs[0]._renderer.style == "dark" else (232, 232, 228)
        fg = (225, 228, 235) if bg[0] < 100 else (30, 30, 30)
        dim = (140, 146, 160) if bg[0] < 100 else (105, 105, 105)
        surface.fill(bg)
        w = PANEL + 2 * MARGIN
        for k, env in enumerate(self.envs):
            frame = env.render()
            surface.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (k * w, HEADER))
            surface.blit(big.render(TYPES[k][1], True, fg), (k * w + MARGIN, 8))
            surface.blit(small.render(self.metric(k), True, dim), (k * w + MARGIN, 34))
        y = HEADER + PANEL + 2 * MARGIN + 6
        surface.blit(big.render(f"{self.name}  ·  paso {self.t}/{self.cfg['steps']}", True, fg), (MARGIN, y))
        words, line, y = self.cfg["text"].split(), "", y + 24
        for word in words:  # wrap the description
            if small.size(line + " " + word)[0] > 3 * w - 2 * MARGIN:
                surface.blit(small.render(line, True, dim), (MARGIN, y))
                line, y = word, y + 16
            else:
                line = (line + " " + word).strip()
        surface.blit(small.render(line, True, dim), (MARGIN, y))


def window_size():
    return 3 * (PANEL + 2 * MARGIN), HEADER + PANEL + 2 * MARGIN + FOOTER + 16


def save_all(out_dir, style):
    import imageio.v3 as iio

    pygame.init()
    surface = pygame.Surface(window_size())
    fonts = pygame.font.Font(None, 26), pygame.font.Font(None, 18)
    for name, cfg in SCENARIOS.items():
        comp, frames = Comparison(name, style), []
        for t in range(cfg["steps"]):
            comp.step()
            if t % 4 == 0:
                comp.draw(surface, fonts)
                frames.append(np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))[::2, ::2])
        path = Path(out_dir) / f"tipos_{name}.gif"
        iio.imwrite(path, np.stack(frames), duration=120, loop=0)
        print(f"{path}: {len(frames)} frames, {path.stat().st_size // 1024} KB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="rodar")
    ap.add_argument("--style", choices=["dark", "paper"], default="dark")
    ap.add_argument("--save", action="store_true", help="write gifs to stages/03_entorno/output/ and exit")
    args = ap.parse_args()
    if args.save:
        save_all(Path(__file__).resolve().parent.parent / "stages" / "03_entorno" / "output", args.style)
        return

    pygame.init()
    screen = pygame.display.set_mode(window_size())
    fonts = pygame.font.Font(None, 26), pygame.font.Font(None, 18)
    clock = pygame.time.Clock()
    names = list(SCENARIOS)
    comp, paused, style = Comparison(args.scenario, args.style), False, args.style
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                if pygame.K_1 <= ev.key <= pygame.K_4:
                    comp = Comparison(names[ev.key - pygame.K_1], style)
                elif ev.key == pygame.K_r:
                    comp = Comparison(comp.name, style)
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_p:
                    style = "paper" if style == "dark" else "dark"
                    for env in comp.envs:
                        env._renderer.set_style(style)
        if not paused and comp.t < comp.cfg["steps"]:
            comp.step()
        pygame.display.set_caption(f"MagSwarm-RL · tipos de robot · 1 rodar  2 frecuencia  3 ensamble  4 giro"
                                   + ("  ·  PAUSA" if paused else ""))
        comp.draw(screen, fonts)
        pygame.display.flip()
        clock.tick(20)


if __name__ == "__main__":
    main()
