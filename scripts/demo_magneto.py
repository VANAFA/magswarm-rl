"""Real-time demo of M.A.G.N.E.T.O.: the trained SAC + HER policies drive the actuator in Reach (Llevar, one robot)
and Gather (Juntar, 3 and 5 robots) at the speed of the simulated rig.

    .venv\\Scripts\\python scripts\\demo_magneto.py        (Windows)
    .venv/bin/python scripts/demo_magneto.py             (Linux / macOS)

Clock: every control step is 50 ms of simulated time (``PhysicsParams.control_dt``) and the loop runs as many steps
as the wall clock asks for, so at x1 one simulated second takes one second on screen. The speed slider goes from
slow motion (x0.1) to fast motion (x8). The panel shows the measured speed, in red when this computer cannot keep up
with the one asked for (frames are dropped first; fast motion with 5 robots is the first to hit the limit). The
robots follow their path inside each control step (sampled every 2.5 ms of simulation) and are drawn bigger than their
0.6 x 0.3 mm (see the scale bar), one colour each. In Gather they chain into strings a few mm long, where the enlarged
robots overlap: while the swarm is compact a magnifier in a corner shows it at its true size and spacing.

What is on the table: under it, the actuator of Yang et al. (Device 2024) seen from above, a bar with two permanent
magnets (N up, S up) turned by a motor about a vertical shaft (the white dot), on a stage that moves it in x/y (green
arrow: stage velocity) and in z (closer = stronger field). The colours are the field the robots feel: red where it
points up, blue down, lavender along the table.

In Gather goals are chained: once the swarm reaches one it holds it for a moment and a new one appears, without
resetting the episode. In Reach every automatic goal starts a fresh episode, as in the evaluation (magnets far, motor
stopped): chained, the Reach policy reached 21 of 25 goals; from fresh starts, 37 of 40 (median 1.3 s; the
hand-written controller 34 of 40, median 3.4 s). A click moves the goal without a reset in both tasks.

Keys: 1 Llevar, 2 Juntar 3 robots, 3 Juntar 5 robots; the robots slider (drag or wheel), [ ] or PgDn/PgUp change
the robot count of the scenario on screen, 1 to 30, at any time (every observation is a density grid, so any policy
drives any N; only the trained N was evaluated; in Llevar robot 1 is the one taken to the goal, the rest are dragged
along; above ~15 robots this computer may fall behind real time); click the table to place the goal (wheel: radius in Juntar);
M SAC + HER <-> hand-written controller; P the team's own PPO (Llevar: seeds 0 and 3, the best and the worst of
five; Juntar 3: seed 0), if its weights are in runs/ (scripts/ppo_propio.py writes them, ~3.5 min a seed); C race of
SAC + HER, PPO (when there is one) and the hand-written controller; A automatic tour (on at start);
speed: drag the slider (or wheel over it), arrows step x0.1 ... x8, S back to real time; Space pause;
N new layout; B field map; T trails; V torque on the robots (per robot: the local in-plane field B as a lavender
arrow and the in-plane torque m x B as a yellow arc from the robot's north end towards B; it spins the robot, best seen
in slow motion and in the magnifier, which also follows the robot in Llevar);
F11 full screen <-> window; D next monitor; Esc quit. It opens full screen on the primary monitor (--windowed,
--display N to change that).

Policies (``runs/`` is not in git; pass other checkpoints with the flags below):
    Reach      runs/sac_her_s0/last_model.zip (the team's run) or runs/demo_reach_sac_her_s0/ (same protocol)
    Gather 3   runs/sac_her_gather_n3_s0/last_model.zip
    Gather 5   runs/sac_her_gather_n5_s1/last_model.zip
Gather seeds chosen by chaining 25 goals without reset: both reach all of them, in 1.7-1.8 s on average.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------------------------------------------

BG = (8, 10, 15)
TABLE = (17, 20, 28)
PANEL = (12, 14, 20)
CARD = (20, 23, 32)
CARD_EDGE = (34, 39, 52)
TEXT = (232, 235, 242)
DIM = (136, 144, 162)
FAINT = (72, 79, 96)
RL_COLOR = (88, 232, 176)
MANUAL_COLOR = (255, 176, 84)
PPO_COLOR = (186, 150, 255)
GOAL = (110, 240, 160)
NORTH = (255, 96, 64)
SOUTH = (72, 144, 255)
FLAT = (190, 180, 235)
ROBOT_GLOW = (255, 196, 110)
# one colour per robot, so each one can be followed inside the swarm (and its trail matches it)
ROBOT_COLORS = ((255, 246, 222), (255, 200, 60), (255, 120, 190), (110, 210, 255), (180, 150, 255))
OUTLINE = (6, 8, 12)
SLOW_COLOR = (190, 180, 235)
FAST_COLOR = (110, 170, 255)
FONTS = "segoeui,inter,helveticaneue,dejavusans,arial"

# ---------------------------------------------------------------------------------------------------------------
# Demo protocol
# ---------------------------------------------------------------------------------------------------------------

TIMEOUT_STEPS = 300  # the training episode: 15 s
HOLD_S = 1.6  # time on a reached goal before the next one
GOALS_PER_LAYOUT = 6  # chained goals before a fresh start
MIN_GOAL_JUMP = 35.0  # mm between the swarm and a new automatic goal
TOUR = [("reach", False, 4), ("gather3", False, 4), ("gather5", False, 4), ("reach", True, 3)]
SPEED_MIN, SPEED_MAX = 0.1, 8.0  # the speed slider: simulated seconds per wall second, log scale
SPEED_MARKS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # ticks; the slider snaps to them and the arrow keys step them
STEP_BUDGET_S = 0.04  # simulation time per frame before the backlog is dropped (keeps >= ~20 fps in fast motion)
TRAIL_S = 1.4  # trail length in simulated seconds at x1; in fast motion it grows with the speed (up to x4)
ROBOTS_MIN, ROBOTS_MAX = 1, 30  # robot count, any scenario (slider, [ ] and PgUp/PgDn)
ROBOTS_MARKS = (1, 5, 10, 15, 20, 25, 30)  # ticks of the robots slider
VARIABLE = "gather5"  # the scenario --robots applies to
# the team's own PPO (scripts/ppo_propio.py), with its final deterministic evaluation success from the report
PPO_RUNS = {
    "reach": (("runs/ppo_propio_s0.pt", 0, 85), ("runs/ppo_propio_s3.pt", 3, 10)),
    "gather3": (("runs/ppo_propio_gather_n3_s0.pt", 0, 5),),
}
NOBUF = {"replay_buffer_class": None, "replay_buffer_kwargs": {}, "buffer_size": 1, "learning_starts": 0}


@dataclass
class Spec:
    key: str
    task: str
    n: int
    title: str
    subtitle: str
    candidates: tuple
    chain: bool  # automatic goals follow on without a reset (Gather) or each starts a fresh episode (Reach)


SPECS = {
    "reach": Spec("reach", "reach", 1, "LLEVAR", "un robot hasta el punto (tolerancia 5 mm)",
                  ("runs/sac_her_s0/last_model.zip", "runs/demo_reach_sac_her_s0/last_model.zip",
                   "runs/demo_reach_sac_her_s0/best_model.zip"), False),
    "gather3": Spec("gather3", "gather", 3, "JUNTAR · 3", "tres robots dentro del círculo",
                    ("runs/sac_her_gather_n3_s0/last_model.zip",), True),
    "gather5": Spec("gather5", "gather", 5, "JUNTAR · 5", "cinco robots dentro del círculo",
                    ("runs/sac_her_gather_n5_s1/last_model.zip",), True),
}
ORDER = ["reach", "gather3", "gather5"]


# ---------------------------------------------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Controller:
    label: str
    detail: str
    color: tuple
    act: Callable
    learned: bool
    short: str = ""  # name in the race columns and the results ("SAC", "PPO s0", ...)

    @property
    def name(self) -> str:
        return self.short or self.label.split()[0]


def policy_controller(path: Path) -> Controller:
    from stable_baselines3 import SAC

    model = SAC.load(path, device="cpu", custom_objects=NOBUF)
    return Controller("SAC + HER", path.parent.name, RL_COLOR,
                      lambda env, obs: model.predict(obs, deterministic=True)[0], True)


def ppo_controller(path: Path, task: str, n: int, seed: int, success: int) -> Controller:
    """The team's own PPO: the actor's mean on the flattened observation scaled to [-1, 1], as in its evaluation."""
    import gymnasium as gym
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from ppo_propio import ActorCritico
    from magswarm.env import make_env

    space = make_env(task, **({"n_particles": n} if task == "gather" else {})).observation_space
    flat = gym.spaces.flatten_space(space)
    lo, hi = flat.low, flat.high
    model = ActorCritico(flat.shape[0], 4)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    def act(env, obs):
        x = 2.0 * (gym.spaces.flatten(space, obs) - lo) / (hi - lo) - 1.0
        with torch.no_grad():
            return model.actor(torch.as_tensor(x, dtype=torch.float32)).numpy()

    return Controller("PPO propio", f"semilla {seed} · {success} % en la evaluación", PPO_COLOR, act, True,
                      short=f"PPO s{seed}")


def manual_controller(task: str) -> Controller:
    from magswarm.baselines import BASELINES

    return Controller("Controlador manual", "arrastre orbital, regla geométrica", MANUAL_COLOR,
                      lambda env, obs: BASELINES[task](env), False)


# ---------------------------------------------------------------------------------------------------------------
# Field map: the field is rigid with the bar, so it is computed once in the bar frame for a ladder of gaps and
# then looked up (rotated and translated) every frame. |B| and B_z do not change under the rotation.
# ---------------------------------------------------------------------------------------------------------------


class FieldAtlas:
    def __init__(self, params, extent: float = 176.0, step: float = 2.0, n_gaps: int = 16):
        import hashlib

        from magswarm.physics import Rig, field_at

        u = np.arange(-extent, extent + 1e-9, step)
        self.gaps = np.linspace(*params.gap_range, n_gaps)
        self.u0, self.h, self.m = -extent, step, len(u)
        key = repr((params.gap_range, params.rig_radius, params.magnet_size, params.magnet_polarization,
                    params.gap_offset, extent, step, n_gaps))
        cache = ROOT / "runs" / "demo_cache" / f"field_atlas_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"
        if cache.exists():
            data = np.load(cache)
            self.mag, self.bz = data["mag"], data["bz"]
            return
        uu, vv = np.meshgrid(u, u, indexing="ij")
        pts = np.stack([uu.ravel(), vv.ravel()], axis=-1)
        mag, bz = [], []
        for g in self.gaps:
            b, _ = field_at(pts, Rig(np.zeros(2), float(g)), params)
            mag.append(np.linalg.norm(b, axis=1).reshape(len(u), len(u)))
            bz.append(b[:, 2].reshape(len(u), len(u)))
        self.mag, self.bz = np.stack(mag).astype(np.float32), np.stack(bz).astype(np.float32)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, mag=self.mag, bz=self.bz)
        except OSError:
            pass

    def sample(self, x, y, xy, gap, angles):
        """Mean |B| and B_z (mT) at table points over the bar angles given (motion blur)."""
        gi = float(np.interp(gap, self.gaps, np.arange(len(self.gaps))))
        g0 = min(int(gi), len(self.gaps) - 2)
        t = gi - g0
        mag = (1 - t) * self.mag[g0] + t * self.mag[g0 + 1]
        bz = (1 - t) * self.bz[g0] + t * self.bz[g0 + 1]
        dx, dy = x - xy[0], y - xy[1]
        acc_m = np.zeros_like(x)
        acc_z = np.zeros_like(x)
        top = self.m - 1.001
        for a in angles:
            c, s = math.cos(a), math.sin(a)
            fi = np.clip((dx * c + dy * s - self.u0) / self.h, 0, top)
            fj = np.clip((-dx * s + dy * c - self.u0) / self.h, 0, top)
            i0, j0 = fi.astype(np.int32), fj.astype(np.int32)
            ti, tj = fi - i0, fj - j0
            w00, w10, w01, w11 = (1 - ti) * (1 - tj), ti * (1 - tj), (1 - ti) * tj, ti * tj
            acc_m += w00 * mag[i0, j0] + w10 * mag[i0 + 1, j0] + w01 * mag[i0, j0 + 1] + w11 * mag[i0 + 1, j0 + 1]
            acc_z += w00 * bz[i0, j0] + w10 * bz[i0 + 1, j0] + w01 * bz[i0, j0 + 1] + w11 * bz[i0 + 1, j0 + 1]
        return acc_m / len(angles), acc_z / len(angles)


# ---------------------------------------------------------------------------------------------------------------
# One environment with its controller, interpolation state, trails and per-goal bookkeeping
# ---------------------------------------------------------------------------------------------------------------


SAMPLE_EVERY = 5  # MuJoCo calls between robot samples inside a control step (100 calls of 0.5 ms: 20 samples)


class StepRecorder:
    """Robot poses inside each control step, read every few ``mujoco.mj_step`` calls.

    When the magnets come close and spin fast, a robot can be flung around the actuator at ~1 m/s for a few control
    steps (40-90 mm between two 20 Hz samples). Drawn as straight lines between samples it would cut chords across
    the orbit and show the wrong speed. The wrapper calls MuJoCo with the same arguments and only reads ``data``, so
    the simulation stays bit-for-bit the one of training and evaluation."""

    active: Optional[list] = None  # [data, bodies, samples, calls] of the world being stepped

    @classmethod
    def install(cls):
        import mujoco

        if getattr(mujoco.mj_step, "demo_recorder", False):
            return
        original = mujoco.mj_step

        def mj_step(model, data, nstep=1):
            original(model, data, nstep=nstep)
            rec = cls.active
            if rec is not None and rec[0] is data:
                rec[3] += 1
                if rec[3] % SAMPLE_EVERY == 0:
                    b = rec[1]
                    rec[2].append((rec[3], data.xpos[b, :2].copy(), data.xmat[b][:, [0, 1, 3, 4]].copy()))

        mj_step.demo_recorder = True
        mujoco.mj_step = mj_step


def snapshot(env) -> dict:
    w, r = env.world, env.world.rig
    rot = w.rot
    return dict(pos=w.pos, mat=rot[:, :2, :2].reshape(-1, 4).copy(), xy=r.xy.copy(),
                gap=float(r.gap), angle=float(r.angle), freq=float(r.freq), vel=r.vel.copy())


def spin_delta(a: dict, b: dict, dt: float) -> float:
    """Clockwise rotation (rad, unwrapped) of the bar between two snapshots, using the motor speed."""
    expected = 2 * math.pi * 0.5 * (a["freq"] + b["freq"]) * dt
    d = (a["angle"] - b["angle"]) % (2 * math.pi)
    return d + 2 * math.pi * round((expected - d) / (2 * math.pi))


def blend(a: dict, b: dict, t: float, dt: float) -> dict:
    """The actuator between two control steps (the robots follow the recorded path, ``Scene.state``)."""
    out = {k: a[k] + (b[k] - a[k]) * t for k in ("xy", "gap", "freq")}
    out["angle"] = (a["angle"] - spin_delta(a, b, dt) * t) % (2 * math.pi)
    out["vel"] = b["vel"]
    return out


class Scene:
    def __init__(self, spec: Spec, controller: Controller):
        from magswarm.env import make_env

        kw = {"n_particles": spec.n}  # every policy sees a density grid, so any N fits its observation
        self.spec, self.controller = spec, controller
        self.env = make_env(spec.task, task_kwargs={"sparse": True}, terminate_on_success=False,
                            max_steps=10**9, **kw)
        self.dt = self.env.base_physics.control_dt
        self.history: deque = deque()
        StepRecorder.install()

    # ---- episode and goals ----
    def reset(self, seed: int, goal=None):
        self.obs, _ = self.env.reset(seed=seed, options=None if goal is None else {"goal": goal})
        self.prev = self.cur = snapshot(self.env)
        alpha = np.asarray(self.env.world.alpha, dtype=float)
        self.cos_a, self.sin_a = np.cos(alpha), np.sin(alpha)  # magnetization angle in each robot's frame
        self._set_path([0.0, 1.0], [self.cur["pos"]] * 2, [self.cur["mat"]] * 2)
        self.action = np.zeros(4)
        self.swarm_speed = 0.0
        self.sim_time = 0.0
        # robot path of every control step (times, positions), for the trails: enough for the longest one
        self.history = deque([(np.zeros(1), np.asarray(self.cur["pos"], dtype=float)[None])],
                             maxlen=int(TRAIL_S * 4 / self.dt) + 4)
        self._new_goal_state()

    def _set_path(self, f, pos, mat):
        """Robot poses inside the last control step, at fractions ``f`` (0 = previous step, 1 = this one)."""
        self.path_f = np.asarray(f, dtype=float)
        self.path_p = np.stack([np.asarray(p, dtype=float) for p in pos])  # (samples, robots, 2)
        self.path_m = np.stack([np.asarray(m, dtype=float) for m in mat])  # (samples, robots, 4): R[:2, :2]

    def state(self, t: float) -> dict:
        """Everything to draw at fraction ``t`` of the last control step."""
        st = blend(self.prev, self.cur, t, self.dt)
        f = self.path_f
        j = min(len(f) - 2, max(0, int(np.searchsorted(f, t, side="right")) - 1))
        u = min(1.0, max(0.0, (t - f[j]) / max(1e-9, f[j + 1] - f[j])))
        st["pos"] = self.path_p[j] + (self.path_p[j + 1] - self.path_p[j]) * u
        m = self.path_m[j] + (self.path_m[j + 1] - self.path_m[j]) * u
        st["axis"] = m[:, [0, 2]]  # the robot's long axis, projected on the table
        st["moment"] = np.stack([m[:, 0] * self.cos_a + m[:, 1] * self.sin_a,
                                 m[:, 2] * self.cos_a + m[:, 3] * self.sin_a], axis=-1)
        return st

    def set_goal(self, goal):
        self.env.goal = np.asarray(goal, dtype=np.float64)
        self.obs = self.env._get_obs()
        self._new_goal_state()

    def _new_goal_state(self):
        self.goal_steps = 0
        self.reached_at: Optional[float] = None
        self.success_now = False
        self.recorded = False
        self.new_success = False

    @property
    def goal_time(self) -> float:
        return self.goal_steps * self.dt

    def achieved(self) -> np.ndarray:
        return self.env.task.achieved_goal(self.env.world.pos)

    # ---- one control step ----
    def step(self):
        env = self.env
        self.prev = self.cur
        self.action = np.clip(np.asarray(self.controller.act(env, self.obs), dtype=np.float32), -1, 1)
        rec = StepRecorder.active = [env.world.data, env.world.bodies, [], 0]
        try:
            self.obs, _, _, _, info = env.step(self.action)
        finally:
            StepRecorder.active = None
        self.cur = snapshot(env)
        calls, inside = rec[3], [s for s in rec[2] if s[0] < rec[3]]
        self._set_path([0.0] + [s[0] / calls for s in inside] + [1.0],
                       [self.prev["pos"]] + [s[1] for s in inside] + [self.cur["pos"]],
                       [self.prev["mat"]] + [s[2] for s in inside] + [self.cur["mat"]])
        self.goal_steps += 1
        self.sim_time += self.dt
        self.history.append((self.sim_time - self.dt * (1 - self.path_f[1:]), self.path_p[1:]))
        # speed along the path of the centroid (a straight line between steps would miss the orbit)
        centroid = self.path_p.mean(axis=1)
        v = float(np.linalg.norm(np.diff(centroid, axis=0), axis=1).sum()) / self.dt
        self.swarm_speed = 0.75 * self.swarm_speed + 0.25 * v
        self.success_now = bool(info["is_success"])
        if self.success_now and self.reached_at is None:
            self.reached_at = self.goal_time
            self.new_success = True


# ---------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------


class Ui:
    """Fonts and a cache of rendered text (rendering text is the slowest part of the panel)."""

    def __init__(self, pg, scale: float):
        self.pg, self.scale = pg, scale
        self.cache = {}
        self.fonts = {}

    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = self.pg.font.SysFont(FONTS, max(9, int(size * self.scale)), bold=bold)
        return self.fonts[key]

    def text(self, s: str, size: int, color, bold: bool = False):
        key = (s, size, color, bold)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) > 3000:
                self.cache.clear()
            surf = self.cache[key] = self.font(size, bold).render(s, True, color)
        return surf


def glow_sprite(pg, radius: int, color, strength: float = 1.0):
    """RGB sprite for additive blending: a soft radial falloff."""
    size = 2 * radius + 1
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / radius
    w = np.clip(1 - d, 0, 1) ** 2.2 * strength
    arr = (np.array(color)[None, None, :] * w[..., None]).astype(np.uint8)
    return pg.surfarray.make_surface(np.ascontiguousarray(arr.transpose(1, 0, 2)))


def shadow_sprite(pg, radius: int, strength: float):
    """A soft dark disc (normal alpha blending) that separates a robot from the bright field map underneath."""
    size = 2 * radius + 1
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / radius
    s = pg.Surface((size, size), pg.SRCALPHA)
    s.fill((*OUTLINE, 0))
    alpha = pg.surfarray.pixels_alpha(s)
    alpha[:] = (np.clip(1 - d, 0, 1) ** 1.4 * 255 * strength).astype(np.uint8).T
    del alpha
    return s


def lerp_color(c0, c1, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def speed_to_u(v: float) -> float:
    """Position (0..1) of a speed on the log-scale slider."""
    return math.log(v / SPEED_MIN) / math.log(SPEED_MAX / SPEED_MIN)


def u_to_speed(u: float) -> float:
    u = min(1.0, max(0.0, u))
    for m in SPEED_MARKS:  # snap to the ticks, so x1 is easy to hit with the mouse
        if abs(u - speed_to_u(m)) < 0.025:
            return m
    return float(f"{SPEED_MIN * (SPEED_MAX / SPEED_MIN) ** u:.2g}")


def fmt_speed(v: float) -> str:
    return f"{v:.2g}".replace(".", ",")


class TableView:
    """Draws one scene in a square rect: field map, actuator, goal, trails, robots and effects."""

    def __init__(self, pg, ui: Ui, rect, params, atlas: FieldAtlas, field_res: int = 64):
        self.pg, self.ui, self.rect, self.params, self.atlas = pg, ui, pg.Rect(rect), params, atlas
        self.L = params.table_size
        self.ppu = self.rect.width / self.L
        c = (np.arange(field_res) + 0.5) * self.L / field_res
        gx, gy = np.meshgrid(c, c[::-1])  # row 0 = top of the screen = high y
        self.fx, self.fy = gx.astype(np.float32), gy.astype(np.float32)
        self.overlay = pg.Surface(self.rect.size, pg.SRCALPHA)
        self.grid = self._grid_surface()
        self.robot_scale = float(max(1, round(15.0 * ui.scale / (params.robot_size[0] * self.ppu))))
        half_l = 0.5 * params.robot_size[0] * self.ppu * self.robot_scale
        self.shadow = shadow_sprite(pg, int(half_l + 6 * ui.scale), 0.55)
        self.goal_glow = glow_sprite(pg, int(70 * ui.scale), GOAL, 0.22)
        self.effects: list = []
        # magnifier (Gather): the swarm at its true geometry, so robots chained 0.6 mm apart can be told apart
        self.lens_r = int(0.16 * self.rect.width)
        self.lens_surf = pg.Surface((2 * self.lens_r + 1, 2 * self.lens_r + 1), pg.SRCALPHA)
        self.lens_mask = pg.Surface(self.lens_surf.get_size(), pg.SRCALPHA)
        self.lens_mask.fill((255, 255, 255, 0))
        pg.draw.circle(self.lens_mask, (255, 255, 255, 255), (self.lens_r, self.lens_r), self.lens_r)
        self.lens_view: Optional[float] = None  # mm from the centre to the rim, eased
        self.lens_corner: Optional[int] = None
        self.lens_alpha = 0.0  # shown only while the swarm is compact (spread out, the table view separates them)

    # ---- coordinates (local to the rect) ----
    def px(self, p):
        return (float(p[0]) * self.ppu, (self.L - float(p[1])) * self.ppu)

    def to_mm(self, screen_xy):
        x = (screen_xy[0] - self.rect.x) / self.ppu
        y = self.L - (screen_xy[1] - self.rect.y) / self.ppu
        return np.array([x, y])

    def contains(self, screen_xy) -> bool:
        return self.rect.collidepoint(screen_xy)

    # ---- static layers ----
    def _grid_surface(self):
        pg = self.pg
        s = pg.Surface(self.rect.size, pg.SRCALPHA)
        for mm in range(10, int(self.L), 10):
            major = mm % 30 == 0
            col = (255, 255, 255, 30 if major else 14)
            x = mm * self.ppu
            y = (self.L - mm) * self.ppu
            pg.draw.line(s, col, (x, 0), (x, self.rect.height), 1)
            pg.draw.line(s, col, (0, y), (self.rect.width, y), 1)
        return s

    # ---- main entry ----
    def draw(self, surf, scene: Scene, alpha: float, opts: dict, wall: float):
        pg = self.pg
        st = scene.state(alpha)
        table = surf.subsurface(self.rect)
        if opts["field"]:
            self._draw_field(table, st)
        else:
            table.fill(TABLE)
        table.blit(self.grid, (0, 0))
        self._draw_actuator(table, st)
        ov = self.overlay
        ov.fill((0, 0, 0, 0))
        self._draw_goal(table, ov, scene, wall)
        if opts["trails"]:
            self._draw_trails(ov, scene, st, alpha, TRAIL_S * min(4.0, max(1.0, opts["speed"])))
        table.blit(ov, (0, 0))
        self._draw_swarm_shape(table, scene, st)
        self._draw_robots(table, st)
        self._draw_effects(table, wall)
        self._draw_scale_bar(table)
        st["torque"] = self._torque(st) if opts.get("torque") else None
        if st["torque"] is not None:
            centres = [self.px(p) for p in st["pos"]]
            self._torque_marks(table, centres, st, 0.5 * self.params.robot_size[0] * self.ppu * self.robot_scale)
        self._draw_lens(table, scene, st)
        pg.draw.rect(surf, CARD_EDGE, self.rect.inflate(4, 4), width=2, border_radius=6)

    def _draw_field(self, table, st):
        pg = self.pg
        sweep = 2 * math.pi * st["freq"] * 0.05  # persistence: one control step of blur
        k = 1 + min(5, int(sweep / 0.6))
        angles = [st["angle"] + sweep * j / max(1, k - 1) for j in range(k)] if k > 1 else [st["angle"]]
        mag, bz = self.atlas.sample(self.fx, self.fy, st["xy"], st["gap"], angles)
        v = np.sqrt(np.clip(mag / 160.0, 0, 1))[..., None] * 0.62
        f = np.clip(bz / np.maximum(mag, 1e-6), -1, 1)
        up, down = np.clip(f, 0, 1)[..., None], np.clip(-f, 0, 1)[..., None]
        tint = up * np.array(NORTH) + down * np.array(SOUTH) + (1 - np.abs(f))[..., None] * np.array(FLAT)
        rgb = np.array(TABLE)[None, None, :] * (1 - v) + tint * v
        small = pg.surfarray.make_surface(np.ascontiguousarray(rgb.astype(np.uint8).transpose(1, 0, 2)))
        table.blit(pg.transform.smoothscale(small, self.rect.size), (0, 0))

    def _draw_actuator(self, table, st):
        """Under the table: the two blocks, the shaft and the stage velocity. Spinning fast, the blocks become the
        ring they sweep (as a camera would see them); the field map above already shows where they push."""
        pg, p, ui = self.pg, self.params, self.ui
        e_len, e_wid = 0.5 * p.magnet_size[0], 0.5 * p.magnet_size[1]
        strength = 0.35 + 0.65 * (p.gap_range[1] - st["gap"]) / (p.gap_range[1] - p.gap_range[0])
        c = self.px(st["xy"])
        a = st["angle"]
        e = np.array([math.cos(a), math.sin(a)])
        n = np.array([-e[1], e[0]])
        blur = min(1.0, max(0.0, (st["freq"] - 1.5) / 3.0))  # 0 below 1.5 Hz, 1 above 4.5 Hz
        if blur > 0:  # the circle the block centres sweep
            col = lerp_color(TABLE, DIM, 0.45 * strength * blur)
            pg.draw.circle(table, col, c, p.rig_radius * self.ppu, max(1, int(1.5 * ui.scale)))
        if blur < 1:
            w = max(1, int(2 * ui.scale))
            for sign, colr in ((1, NORTH), (-1, SOUTH)):
                cc = st["xy"] + sign * p.rig_radius * e
                pts = [self.px(cc + sa * e_len * e + sb * e_wid * n) for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
                pg.draw.polygon(table, lerp_color(TABLE, colr, 0.8 * strength * (1 - blur)), pts, w)
                t = ui.text("N" if sign > 0 else "S", 15, lerp_color(TABLE, colr, 0.9 * strength * (1 - blur)), True)
                table.blit(t, t.get_rect(center=self.px(cc)))
            pg.draw.line(table, lerp_color(TABLE, DIM, 0.6 * strength * (1 - blur)), self.px(st["xy"] + p.rig_radius * e),
                         self.px(st["xy"] - p.rig_radius * e), max(1, int(3 * ui.scale)))
        pg.draw.circle(table, TEXT, c, max(3, int(5 * self.ui.scale)))
        v = st["vel"][:2]
        if np.linalg.norm(v) > 0.5:
            head = self.px(st["xy"] + 0.9 * v)
            pg.draw.line(table, RL_COLOR, c, head, max(1, int(2 * self.ui.scale)))
            self._arrow_head(table, c, head, RL_COLOR, 8 * self.ui.scale)

    def _arrow_head(self, surf, tail, head, color, size):
        dx, dy = head[0] - tail[0], head[1] - tail[1]
        n = math.hypot(dx, dy)
        if n < 1e-6:
            return
        ux, uy = dx / n, dy / n
        pts = [head, (head[0] - ux * size - uy * size * 0.6, head[1] - uy * size + ux * size * 0.6),
               (head[0] - ux * size + uy * size * 0.6, head[1] - uy * size - ux * size * 0.6)]
        self.pg.draw.polygon(surf, color, pts)

    def _draw_goal(self, table, ov, scene: Scene, wall: float):
        pg, ui = self.pg, self.ui
        goal = scene.env.goal
        c = self.px(goal[:2])
        ok = scene.success_now
        pulse = 0.5 + 0.5 * math.sin(wall * 4.0)
        if ok:
            table.blit(self.goal_glow, self.goal_glow.get_rect(center=c), special_flags=pg.BLEND_ADD)
        if scene.spec.task == "reach":
            r = scene.env.task.tolerance * self.ppu
            pg.draw.circle(ov, (*GOAL, 55 if ok else 24), c, r)
            pg.draw.circle(ov, (*GOAL, 230), c, r, max(1, int(2 * ui.scale)))
            arm = r + (10 + 4 * pulse) * ui.scale
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pg.draw.line(ov, (*GOAL, 230), (c[0] + dx * (r + 3), c[1] + dy * (r + 3)),
                             (c[0] + dx * arm, c[1] + dy * arm), max(1, int(2 * ui.scale)))
            robot = self.px(scene.cur["pos"][0])
            self._dashed_line(ov, (*GOAL, 90), robot, c, 6 * ui.scale)
        else:
            r = goal[2] * self.ppu
            pg.draw.circle(ov, (*GOAL, 34 if ok else 16), c, r)
            self._dashed_circle(ov, (*GOAL, 235), c, r, max(1, int(2 * ui.scale)))
            pg.draw.circle(ov, (*GOAL, 70), c, goal[2] / 4 * self.ppu, 1)  # centroid tolerance R/4
            pg.draw.circle(ov, (*GOAL, 200), c, max(2, int(3 * ui.scale)))

    def _draw_swarm_shape(self, table, scene: Scene, st):
        """Gather: the swarm's centroid and its 2 sigma circle, the two numbers the success criterion compares."""
        if scene.spec.task != "gather":
            return
        pos = st["pos"]
        cen = pos.mean(axis=0)
        spread = 2 * math.sqrt(float(np.mean(np.sum((pos - cen) ** 2, axis=1))))
        c = self.px(cen)
        col = lerp_color(TABLE, TEXT, 0.55)
        self._dashed_circle(table, col, c, max(2.0, spread * self.ppu), 1, dashes=48)
        s = 6 * self.ui.scale
        self.pg.draw.line(table, col, (c[0] - s, c[1]), (c[0] + s, c[1]), 1)
        self.pg.draw.line(table, col, (c[0], c[1] - s), (c[0], c[1] + s), 1)

    def _draw_trails(self, ov, scene: Scene, st, alpha: float, span: float):
        """Trails through the recorded robot path (simulated time, so they keep their shape in slow and fast
        motion), ending at the position being drawn. Drawn as a few polylines that fade with age."""
        pg = self.pg
        now = scene.sim_time - (1 - alpha) * scene.dt
        chunks = [c for c in scene.history if c[0][-1] >= now - span - scene.dt and c[0][0] <= now]
        if not chunks:
            return
        ts = np.concatenate([c[0] for c in chunks])
        pos = np.concatenate([c[1] for c in chunks])  # (points, robots, 2)
        keep = (ts <= now) & (ts >= now - span)
        ts = np.append(ts[keep], now)
        pos = np.concatenate([pos[keep], np.asarray(st["pos"], dtype=float)[None]])
        if len(ts) < 2:
            return
        xs, ys = pos[..., 0] * self.ppu, (self.L - pos[..., 1]) * self.ppu
        bands = 12
        band = np.minimum(bands - 1, ((now - ts) / span * bands).astype(int))  # 0 = newest; contiguous runs
        w = max(1, int(2 * self.ui.scale))
        for k in range(bands):
            idx = np.nonzero(band == k)[0]
            if len(idx) == 0:
                continue
            lo, hi = int(idx[0]), min(len(ts) - 1, int(idx[-1]) + 1)  # one more point joins the newer band
            if hi - lo < 1:
                continue
            a = int(150 * (1 - (k + 0.5) / bands) ** 1.6)
            for i in range(pos.shape[1]):
                col = (*ROBOT_COLORS[i % len(ROBOT_COLORS)], a)
                pg.draw.lines(ov, col, False, np.column_stack((xs[lo:hi + 1, i], ys[lo:hi + 1, i])).tolist(), w)

    def _torque(self, st):
        """In-plane field at every robot and the z torque of its magnetization, sin(m, B) in [-1, 1]: the term
        m_rem x B the physics applies (the induced moment lies along B and adds none)."""
        from magswarm.physics import Rig, field_at

        rig = Rig(np.asarray(st["xy"], dtype=float), float(st["gap"]), angle=float(st["angle"]))
        b, _ = field_at(np.asarray(st["pos"], dtype=float), rig, self.params)
        bxy = b[:, :2]
        m = np.asarray(st["moment"], dtype=float)
        bn = np.linalg.norm(bxy, axis=1)
        mn = np.linalg.norm(m, axis=1)
        tz = (m[:, 0] * bxy[:, 1] - m[:, 1] * bxy[:, 0]) / np.maximum(bn * mn, 1e-9)
        return bxy / np.maximum(bn, 1e-9)[:, None], np.where(bn * mn > 1e-9, tz, 0.0)

    def _torque_marks(self, surf, centres, st, hl):
        """Lavender arrow: direction of B at the robot. Yellow arc: the torque m x B, from the north end to B
        (the angle it closes, so its sense is the spin); hidden under 4 degrees of lag."""
        pg, ui = self.pg, self.ui
        bdir, tz = st["torque"]
        w = max(2, int(2 * ui.scale))
        r = max(8.0 * ui.scale, 1.8 * hl)
        for i, c in enumerate(centres):
            head = (c[0] + bdir[i, 0] * 1.6 * r, c[1] - bdir[i, 1] * 1.6 * r)
            pg.draw.line(surf, FLAT, c, head, w)
            self._arrow_head(surf, c, head, FLAT, 6 * ui.scale)
            m = st["moment"][i]
            if np.linalg.norm(m) < 0.3:
                continue
            a0 = math.atan2(m[1], m[0])  # world angle of the north end; on screen y is flipped by px()
            lag = (math.atan2(bdir[i, 1], bdir[i, 0]) - a0 + math.pi) % (2 * math.pi) - math.pi  # sign of tz
            if abs(lag) < math.radians(4):
                continue
            pts = [(c[0] + r * math.cos(a0 + lag * t / 16), c[1] - r * math.sin(a0 + lag * t / 16)) for t in range(17)]
            pg.draw.lines(surf, (255, 214, 64), False, pts, w + (1 if abs(tz[i]) > 0.5 else 0))
            self._arrow_head(surf, pts[-2], pts[-1], (255, 214, 64), 7 * ui.scale)

    def _draw_robots(self, table, st):
        pg = self.pg
        half_l = 0.5 * self.params.robot_size[0] * self.ppu * self.robot_scale
        half_w = 0.5 * self.params.robot_size[1] * self.ppu * self.robot_scale
        centres = [self.px(p) for p in st["pos"]]
        for c in centres:
            table.blit(self.shadow, self.shadow.get_rect(center=(int(c[0]), int(c[1]))))
        self._robot_shapes(table, centres, st, half_l, half_w, max(1, int(1.5 * self.ui.scale)),
                           max(2, int(2.2 * self.ui.scale)))

    def _robot_shapes(self, surf, centres, st, half_l, half_w, edge, dot):
        """Each robot as its footprint seen from above (shorter when it tilts out of the table), in its own colour,
        with the north end of its magnetization marked."""
        pg = self.pg
        for i, c in enumerate(centres):
            ax = st["axis"][i]
            flat = float(np.linalg.norm(ax))
            ux, uy = (ax / flat) if flat > 1e-6 else (1.0, 0.0)
            uy = -uy
            hl = half_w + (half_l - half_w) * min(1.0, flat)
            vx, vy = -uy, ux
            poly = [(c[0] + sa * hl * ux + sb * half_w * vx, c[1] + sa * hl * uy + sb * half_w * vy)
                    for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            pg.draw.polygon(surf, ROBOT_COLORS[i % len(ROBOT_COLORS)], poly)
            pg.draw.polygon(surf, OUTLINE, poly, edge)  # keeps touching robots apart
            m = st["moment"][i]
            if np.linalg.norm(m) > 0.3:  # north end of the magnetization
                tip = (c[0] + m[0] / np.linalg.norm(m) * hl, c[1] - m[1] / np.linalg.norm(m) * hl)
                pg.draw.circle(surf, OUTLINE, tip, dot + 1)
                pg.draw.circle(surf, NORTH, tip, dot)

    def _draw_lens(self, table, scene: Scene, st):
        """A magnifier in a free corner of the table that follows the swarm: robots at their true size and
        spacing (zoom chosen so the whole swarm fits), joined to the swarm by a thin line. It fades in while the
        swarm is compact, where the enlarged robots of the table view overlap."""
        pg, ui = self.pg, self.ui
        R = self.lens_r
        pos = np.asarray(st["pos"], dtype=float)
        cen = pos.mean(axis=0)
        reach = float(np.max(np.linalg.norm(pos - cen, axis=1))) + 0.5 * self.params.robot_size[0]
        self.lens_alpha += 0.1 * (min(1.0, max(0.0, (8.0 - reach) / 3.0)) - self.lens_alpha)
        target = min(8.0, max(1.8, 1.2 * reach + 0.4))
        self.lens_view = target if self.lens_view is None else self.lens_view + 0.12 * (target - self.lens_view)
        if self.lens_alpha < 0.03:
            return
        fade = self.lens_alpha
        k = R / self.lens_view  # px per mm inside the lens

        # corner: away from the swarm and the goal (bottom left holds the scale bar); switch only when crowded
        W, H = table.get_size()
        m = int(14 * ui.scale) + R
        corners = [(m, m), (W - m, m), (W - m, H - m)]
        keep_off = [self.px(cen), self.px(scene.env.goal[:2])]

        def room(c):
            return min(math.hypot(c[0] - p[0], c[1] - p[1]) for p in keep_off)

        if self.lens_corner is None or room(corners[self.lens_corner]) < 1.4 * R:
            self.lens_corner = max(range(len(corners)), key=lambda i: room(corners[i]))
        lc = corners[self.lens_corner]

        s = self.lens_surf
        s.fill((0, 0, 0, 0))
        pg.draw.circle(s, (12, 14, 20, 236), (R, R), R)
        step = 1.0 if self.lens_view < 5 else (2.0 if self.lens_view < 10 else 5.0)  # mm grid
        g0 = math.floor((cen[0] - self.lens_view) / step) * step
        for j in range(int(2 * self.lens_view / step) + 2):
            x = R + (g0 + j * step - cen[0]) * k
            pg.draw.line(s, (255, 255, 255, 18), (x, 0), (x, 2 * R))
        g0 = math.floor((cen[1] - self.lens_view) / step) * step
        for j in range(int(2 * self.lens_view / step) + 2):
            y = R - (g0 + j * step - cen[1]) * k
            pg.draw.line(s, (255, 255, 255, 18), (0, y), (2 * R, y))
        centres = [(R + (p[0] - cen[0]) * k, R - (p[1] - cen[1]) * k) for p in pos]
        self._robot_shapes(s, centres, st, 0.5 * self.params.robot_size[0] * k, 0.5 * self.params.robot_size[1] * k,
                           max(1, int(1.2 * ui.scale)), max(2, int(0.06 * k)))
        if st.get("torque") is not None:
            self._torque_marks(s, centres, st, 0.5 * self.params.robot_size[0] * k)
        s.blit(self.lens_mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)
        if fade < 0.99:
            s.fill((255, 255, 255, int(255 * fade)), special_flags=pg.BLEND_RGBA_MULT)

        # callout from the swarm to the lens, then the lens, its rim and its scale
        sw = self.px(cen)
        dx, dy = lc[0] - sw[0], lc[1] - sw[1]
        d = math.hypot(dx, dy)
        if d > R + 12:
            edge_pt = (lc[0] - dx / d * R, lc[1] - dy / d * R)
            pg.draw.line(table, lerp_color(TABLE, DIM, 0.7 * fade), sw, edge_pt, 1)
        table.blit(s, (lc[0] - R, lc[1] - R))
        pg.draw.circle(table, lerp_color(TABLE, DIM, 0.9 * fade), lc, R, max(1, int(1.5 * ui.scale)))
        label = ui.text(f"lupa: escala real, cuadrícula de {step:g} mm", 12,  # colour in steps: text cache
                        lerp_color(TABLE, DIM, round(fade * 10) / 10))
        ly = lc[1] + R + int(4 * ui.scale) if lc[1] < H / 2 else lc[1] - R - int(4 * ui.scale) - label.get_height()
        lx = min(W - label.get_width() - 6, max(6, lc[0] - label.get_width() // 2))
        table.blit(label, (lx, ly))

    def burst(self, scene: Scene, text: str, wall: float, color):
        self.effects.append((wall, self.px(scene.env.goal[:2]), text, color))

    def _draw_effects(self, table, wall: float):
        pg, ui = self.pg, self.ui
        keep = []
        for t0, c, text, color in self.effects:
            age = wall - t0
            if age > 1.6:
                continue
            keep.append((t0, c, text, color))
            if age < 0.7:
                k = age / 0.7
                r = (20 + 90 * k) * ui.scale
                pg.draw.circle(table, lerp_color(TABLE, color, 1 - k), c, r, max(1, int(3 * (1 - k) * ui.scale) + 1))
            label = ui.text(text, 22, color, True).copy()
            label.set_alpha(int(255 * min(1.0, 2.2 * (1.6 - age))))
            table.blit(label, label.get_rect(midbottom=(c[0], c[1] - (40 + 30 * age) * ui.scale)))
        self.effects = keep

    def _draw_scale_bar(self, table):
        pg, ui = self.pg, self.ui
        x0, y0 = 16 * ui.scale, self.rect.height - 18 * ui.scale
        x1 = x0 + 10 * self.ppu
        pg.draw.line(table, TEXT, (x0, y0), (x1, y0), 2)
        for x in (x0, x1):
            pg.draw.line(table, TEXT, (x, y0 - 5 * ui.scale), (x, y0 + 1), 2)
        t = ui.text("10 mm", 13, TEXT)
        table.blit(t, t.get_rect(midbottom=((x0 + x1) / 2, y0 - 4 * ui.scale)))
        t = ui.text(f"robots de 0,6 × 0,3 mm dibujados ×{self.robot_scale:.0f}", 12, DIM)
        table.blit(t, (x1 + 12 * ui.scale, y0 - t.get_height() + 2))

    _unit = {}

    def _dashed_circle(self, surf, color, c, r, width, dashes=40):
        if dashes not in self._unit:
            a = 2 * math.pi * np.arange(3 * dashes + 1) / (3 * dashes)
            self._unit[dashes] = (np.cos(a), np.sin(a))
        cs, sn = self._unit[dashes]
        xs, ys = (c[0] + r * cs).tolist(), (c[1] - r * sn).tolist()
        for i in range(0, dashes, 2):
            j = 3 * i
            self.pg.draw.lines(surf, color, False, list(zip(xs[j:j + 4], ys[j:j + 4])), width)

    def _dashed_line(self, surf, color, a, b, dash):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d < 1:
            return
        n = int(d / dash)
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1.0, (i + 1) / n)
            self.pg.draw.line(surf, color, (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                              (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1), 1)


# ---------------------------------------------------------------------------------------------------------------
# The show: scenarios, chained goals, the race, the automatic tour
# ---------------------------------------------------------------------------------------------------------------


class Director:
    def __init__(self, controllers: dict, manual: dict, rng, ppo: Optional[dict] = None):
        self.controllers, self.manual, self.rng = controllers, manual, rng
        self.ppo = ppo or {}
        self.scenes: List[Scene] = []
        self.results: list = []
        self.auto = True
        self.tour_i = 0
        self.seed = 1000
        self.click_radius = 20.0
        self.events: list = []
        self.cache = {}
        self.n = {k: SPECS[k].n for k in SPECS}  # robots in each scenario: starts at what its policy was trained with

    def spec(self, key: str) -> Spec:
        """The scenario as it is now, with the robot count chosen for it (slider or [ ])."""
        n = self.n[key]
        if n == SPECS[key].n:
            return SPECS[key]
        if SPECS[key].task == "reach":
            sub = "el robot 1 hasta el punto (tolerancia 5 mm)" + (f"; los otros {n - 1} van de arrastre" if n > 1 else "")
            return replace(SPECS[key], n=n, title=f"LLEVAR · {n}", subtitle=sub)
        return replace(SPECS[key], n=n, title=f"JUNTAR · {n}", subtitle=f"{n} robots dentro del círculo")

    def set_robots(self, n: int):
        """Change the robot count of the current scenario and restart it with the same drivers."""
        n = int(np.clip(n, ROBOTS_MIN, ROBOTS_MAX))
        if n == self.n[self.key]:
            return
        self.n[self.key] = n
        if self.race:
            self.start(self.key, race=True)
        else:
            self.start(self.key, manual=self.scenes[0].controller)

    def scene(self, key: str, ctrl: Controller) -> Scene:
        spec = self.spec(key)
        k = (key, id(ctrl), spec.n)
        if k not in self.cache:
            self.cache[k] = Scene(spec, ctrl)
        return self.cache[k]

    def start(self, key: str, race: bool = False, manual: bool = False):
        self.key, self.race = key, race and self.controllers[key].learned
        if self.race:
            drivers = [self.controllers[key], *self.ppo.get(key, ())[:1], self.manual[key]]
            self.scenes = [self.scene(key, c) for c in drivers]
        else:
            ctrl = manual if isinstance(manual, Controller) else (self.manual[key] if manual else self.controllers[key])
            self.scenes = [self.scene(key, ctrl)]
        self.goals_done = 0
        self.events.append(("banner", key))
        self.new_layout()

    def new_layout(self):
        self.seed += 1
        for s in self.scenes:
            s.reset(self.seed)
        self.layout_goals = 0
        self.phase, self.hold_left, self.must_reset = "seek", 0, False

    def cycle_ppo(self):
        """P: SAC + HER (or whoever drives) -> PPO of each seed in turn -> back to SAC + HER."""
        options = list(self.ppo.get(self.key, ()))
        if self.race or not options:
            return
        now = self.scenes[0].controller
        nxt = options[options.index(now) + 1] if now in options and options.index(now) + 1 < len(options) else (
            self.controllers[self.key] if now in options else options[0])
        self.start(self.key, manual=nxt)

    def toggle_manual(self):
        if self.race:
            return
        s = self.scenes[0]
        ctrl = self.controllers[self.key] if s.controller is self.manual[self.key] else self.manual[self.key]
        self.start(self.key, manual=ctrl is self.manual[self.key])

    def random_goal(self, s: Scene):
        task, w = s.env.task, s.env.world
        here = s.achieved()[:2]
        for _ in range(60):
            g = task.sample_goal(self.rng, w.pos, s.env.physics)
            if np.linalg.norm(g[:2] - here) > MIN_GOAL_JUMP:
                return g
        return g

    def click_goal(self, mm):
        s = self.scenes[0]
        m = s.env.task.margin
        L = s.env.physics.table_size
        xy = np.clip(mm, m, L - m)
        goal = xy if s.spec.task == "reach" else np.array([xy[0], xy[1], self.click_radius])
        for sc in self.scenes:
            sc.set_goal(goal)
        self.phase, self.hold_left, self.must_reset = "seek", 0, False

    def record(self, s: Scene, t: Optional[float]):
        s.recorded = True
        self.results.append(dict(key=s.spec.key, n=s.spec.n, label=s.controller.label, short=s.controller.name, color=s.controller.color, time=t))
        self.results = self.results[-40:]

    def tick(self):
        """One control step of every scene, then the bookkeeping of goals."""
        for s in self.scenes:
            s.step()
            if s.new_success:
                s.new_success = False
                if not s.recorded:
                    self.record(s, s.reached_at)
                    self.events.append(("success", s))
            if not s.recorded and s.goal_steps >= TIMEOUT_STEPS:
                self.record(s, None)
                self.events.append(("timeout", s))
                self.must_reset = True
        if self.phase == "seek" and all(s.recorded for s in self.scenes):
            self.phase = "hold"
            self.hold_left = int(round(HOLD_S / self.scenes[0].dt))
        elif self.phase == "hold":
            self.hold_left -= 1
            if self.hold_left <= 0:
                self.next_goal()

    def next_goal(self):
        self.goals_done += 1
        self.layout_goals += 1
        if self.auto:
            key, race, n = TOUR[self.tour_i % len(TOUR)]
            if self.goals_done >= n:
                self.advance_tour()
                return
        if self.race or self.must_reset or not SPECS[self.key].chain or self.layout_goals >= GOALS_PER_LAYOUT:
            self.new_layout()
            return
        goal = self.random_goal(self.scenes[0])
        for s in self.scenes:
            s.set_goal(goal)
        self.phase = "seek"

    def advance_tour(self, first: bool = False):
        if not first:
            self.tour_i += 1
        for _ in range(len(TOUR)):
            key, race, _ = TOUR[self.tour_i % len(TOUR)]
            if not race or self.controllers[key].learned:
                break
            self.tour_i += 1
        self.start(key, race=race)


# ---------------------------------------------------------------------------------------------------------------
# App: window, layout, panel and the real-time loop
# ---------------------------------------------------------------------------------------------------------------


def dpi_aware():
    """Per-monitor DPI awareness before SDL starts, so sizes are physical pixels on every monitor: on a scaled
    display (125 %, 150 %) Windows would otherwise blow the window up past the edge of the screen."""
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def open_window(pg, display: int, fullscreen: bool, size=None):
    """(Re)create the window on one monitor and return ``(screen, display)``. Full screen takes that monitor's own
    desktop resolution (borderless, no mode change); windowed fits inside it. A new window is the reliable way to
    change monitor or mode: resizing the old one in place keeps it where it was."""
    if pg.display.get_init() and pg.display.get_surface() is not None:
        pg.display.quit()
    pg.display.init()
    sizes = pg.display.get_desktop_sizes()
    display %= len(sizes)
    if fullscreen:
        screen = pg.display.set_mode((0, 0), pg.FULLSCREEN, display=display)
    else:
        dw, dh = sizes[display]
        screen = pg.display.set_mode(size or (int(dw * 0.85), int(dh * 0.8)), 0, display=display)
    pg.display.set_caption("M.A.G.N.E.T.O. — demo en tiempo real")
    return screen, display


class App:
    def __init__(self, args):
        import pygame as pg

        self.pg, self.args = pg, args
        dpi_aware()
        pg.init()
        self.display = args.display
        self.fullscreen = not args.windowed and args.seconds is None
        self.size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
        self.reopen()
        self.loading("Cargando políticas y precalculando el campo magnético…")

        from magswarm import PhysicsParams

        self.params = PhysicsParams()
        self.atlas = FieldAtlas(self.params)
        self.controllers, self.manual, self.missing = {}, {}, []
        for key in ORDER:
            spec = SPECS[key]
            override = getattr(args, f"{key}_model")
            paths = [Path(override)] if override else [ROOT / c for c in spec.candidates]
            path = next((p for p in paths if p.exists()), None)
            self.manual[key] = manual_controller(spec.task)
            if path is None:
                self.missing.append(key)
                self.controllers[key] = self.manual[key]
                print(f"[demo] {spec.title}: no policy at {', '.join(str(p) for p in paths)}; using the "
                      "hand-written controller", flush=True)
            else:
                self.controllers[key] = policy_controller(path)
                print(f"[demo] {spec.title}: {path}", flush=True)
        self.ppo = {}
        for key, runs in PPO_RUNS.items():
            for rel, seed, success in runs:
                path = ROOT / rel
                if path.exists():
                    spec = SPECS[key]
                    self.ppo.setdefault(key, []).append(ppo_controller(path, spec.task, spec.n, seed, success))
                    print(f"[demo] PPO {spec.title}: {path}", flush=True)
        self.director = Director(self.controllers, self.manual, np.random.default_rng(args.seed), self.ppo)
        self.director.seed = args.seed
        if args.robots is not None:
            self.director.n[args.start or VARIABLE] = int(np.clip(args.robots, ROBOTS_MIN, ROBOTS_MAX))
        self.opts = dict(field=True, trails=True, speed=1.0, torque=bool(getattr(args, "torque", False)))
        self.speed = float(np.clip(args.speed, SPEED_MIN, SPEED_MAX))  # simulated seconds per wall second
        self.paused = False
        self.banner = (None, -10.0)
        self.factor_hist: deque = deque()
        self.views: List[TableView] = []
        self.layout_for = None
        if args.start in SPECS:
            self.director.auto = False
            self.director.start(args.start, race=args.race)
        else:
            self.director.advance_tour(first=True)

    # ---- layout ----
    def loading(self, msg):
        self.screen.fill(BG)
        t = self.ui.text(msg, 22, DIM)
        self.screen.blit(t, t.get_rect(center=(self.screen.get_width() // 2, self.screen.get_height() // 2)))
        self.pg.display.flip()

    def layout(self):
        W, H = self.screen.get_size()
        sc = self.ui.scale
        m = int(24 * sc)
        n = len(self.director.scenes)
        panel = int(max(360 * sc, min(470 * sc, W * (0.3 if n == 1 else 0.24))))
        header = int(46 * sc) if n > 1 else 0
        side = min((W - panel - (n + 2) * m) // n, H - 2 * m - header)
        rects = []
        for i in range(n):
            rects.append(self.pg.Rect(m + i * (side + m), m + header + (H - 2 * m - header - side) // 2, side, side))
        self.panel_x = rects[-1].right + m
        self.panel_w = W - self.panel_x - m
        self.views = [TableView(self.pg, self.ui, r, self.params, self.atlas) for r in rects]
        self.layout_for = (n, W, H)

    def reopen(self):
        self.screen, self.display = open_window(self.pg, self.display, self.fullscreen, self.size)
        self.ui = Ui(self.pg, self.screen.get_height() / 900)
        self.layout_for = None
        # speed slider (x0, x1, y, hit rect), set while drawing the panel; mouse cursor shown
        self.slider, self.dragging, self.cursor = None, False, None
        # robots slider, the same tuple; while dragging the count only applies on release (a new scene each time)
        self.nslider, self.ndragging, self.n_pending = None, False, None

    # ---- input ----
    def handle(self, ev, wall):
        pg, d = self.pg, self.director
        if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
            return False
        if ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
            if self.slider and self.slider[3].collidepoint(ev.pos):
                self.dragging = True
                self.slide_to(ev.pos[0])
            elif self.nslider and self.nslider[3].collidepoint(ev.pos):
                self.ndragging = True
                self.n_pending = self.n_at(ev.pos[0])
            for v in self.views:
                if v.contains(ev.pos):
                    d.auto = False
                    d.click_goal(v.to_mm(ev.pos))
        elif ev.type == pg.MOUSEMOTION and self.dragging:
            self.slide_to(ev.pos[0])
        elif ev.type == pg.MOUSEMOTION and self.ndragging:
            self.n_pending = self.n_at(ev.pos[0])
        elif ev.type == pg.MOUSEBUTTONUP and ev.button == 1:
            self.dragging = False
            if self.ndragging:
                self.ndragging = False
                d.auto = False
                d.set_robots(self.n_pending)
                self.n_pending = None
        elif ev.type == pg.MOUSEWHEEL:
            if self.slider and self.slider[3].collidepoint(pg.mouse.get_pos()):
                self.step_speed(ev.y)
            elif self.nslider and self.nslider[3].collidepoint(pg.mouse.get_pos()):
                d.auto = False
                d.set_robots(d.n[d.key] + ev.y)
            else:
                d.click_radius = float(np.clip(d.click_radius + 1.0 * ev.y, 16.0, 24.0))
        elif ev.type == pg.KEYDOWN:
            k = ev.key
            if k in (pg.K_1, pg.K_2, pg.K_3, pg.K_KP1, pg.K_KP2, pg.K_KP3):
                i = {pg.K_1: 0, pg.K_2: 1, pg.K_3: 2, pg.K_KP1: 0, pg.K_KP2: 1, pg.K_KP3: 2}[k]
                d.auto = False
                d.start(ORDER[i])
            elif k in (pg.K_RIGHTBRACKET, pg.K_PAGEUP, pg.K_LEFTBRACKET, pg.K_PAGEDOWN):
                d.auto = False
                d.set_robots(d.n[d.key] + (1 if k in (pg.K_RIGHTBRACKET, pg.K_PAGEUP) else -1))
            elif k == pg.K_m:
                d.auto = False
                d.toggle_manual()
            elif k == pg.K_p:
                d.auto = False
                d.cycle_ppo()
            elif k == pg.K_c:
                d.auto = False
                d.start(d.key, race=not d.race)
            elif k == pg.K_a:
                d.auto = not d.auto
                if d.auto:
                    d.tour_i = -1
                    d.advance_tour()
            elif k == pg.K_s:
                self.speed = 1.0
            elif k in (pg.K_RIGHT, pg.K_UP, pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                self.step_speed(1)
            elif k in (pg.K_LEFT, pg.K_DOWN, pg.K_MINUS, pg.K_KP_MINUS):
                self.step_speed(-1)
            elif k == pg.K_SPACE:
                self.paused = not self.paused
            elif k == pg.K_n:
                d.new_layout()
            elif k == pg.K_b:
                self.opts["field"] = not self.opts["field"]
            elif k == pg.K_t:
                self.opts["trails"] = not self.opts["trails"]
            elif k == pg.K_v:
                self.opts["torque"] = not self.opts["torque"]
            elif k == pg.K_F11:
                self.fullscreen = not self.fullscreen
                self.reopen()
            elif k == pg.K_d:
                self.display += 1
                self.reopen()
        return True

    def n_at(self, x) -> int:
        x0, x1 = self.nslider[0], self.nslider[1]
        u = min(1.0, max(0.0, (x - x0) / max(1, x1 - x0)))
        return int(round(ROBOTS_MIN + u * (ROBOTS_MAX - ROBOTS_MIN)))

    def slide_to(self, x):
        x0, x1 = self.slider[0], self.slider[1]
        self.speed = u_to_speed((x - x0) / max(1, x1 - x0))

    def step_speed(self, direction: int):
        if direction > 0:
            up = [m for m in SPEED_MARKS if m > self.speed * 1.001]
            self.speed = up[0] if up else SPEED_MAX
        elif direction < 0:
            down = [m for m in SPEED_MARKS if m < self.speed / 1.001]
            self.speed = down[-1] if down else SPEED_MIN

    def update_cursor(self):
        """Hand over the speed slider, crosshair over the tables (a click places the goal)."""
        pg = self.pg
        pos = pg.mouse.get_pos()
        if self.dragging or self.ndragging or any(sl and sl[3].collidepoint(pos) for sl in (self.slider, self.nslider)):
            want = pg.SYSTEM_CURSOR_HAND
        elif any(v.contains(pos) for v in self.views):
            want = pg.SYSTEM_CURSOR_CROSSHAIR
        else:
            want = pg.SYSTEM_CURSOR_ARROW
        if want != self.cursor:
            self.cursor = want
            try:
                pg.mouse.set_cursor(want)
            except pg.error:  # no system cursors (headless)
                pass

    # ---- events from the director ----
    def consume_events(self, wall):
        d = self.director
        for kind, obj in d.events:
            if kind == "banner":
                self.banner = (obj, wall)
            elif kind in ("success", "timeout"):
                if obj in d.scenes and len(self.views) == len(d.scenes):
                    v = self.views[d.scenes.index(obj)]
                    if kind == "success":
                        v.burst(obj, f"{obj.reached_at:.2f} s".replace(".", ","), wall, GOAL)
                    else:
                        v.burst(obj, "no llegó en 15 s", wall, MANUAL_COLOR)
        d.events.clear()

    # ---- panel ----
    def card(self, x, y, w, h):
        self.pg.draw.rect(self.screen, CARD, (x, y, w, h), border_radius=int(10 * self.ui.scale))
        self.pg.draw.rect(self.screen, CARD_EDGE, (x, y, w, h), width=1, border_radius=int(10 * self.ui.scale))

    def bar(self, x, y, w, h, frac, color, signed=False):
        pg, s = self.pg, self.screen
        pg.draw.rect(s, (40, 45, 60), (x, y, w, h), border_radius=h // 2)
        frac = float(np.clip(frac, -1, 1))
        if not signed:
            if frac > 0:
                pg.draw.rect(s, color, (x, y, max(h, int(w * frac)), h), border_radius=h // 2)
            return
        mid = x + w // 2
        if frac >= 0:
            pg.draw.rect(s, color, (mid, y, int(w / 2 * frac), h), border_radius=h // 2)
        else:
            pg.draw.rect(s, color, (mid + int(w / 2 * frac), y, int(-w / 2 * frac), h), border_radius=h // 2)
        pg.draw.line(s, FAINT, (mid, y - 2), (mid, y + h + 1), 1)

    def draw_panel(self, wall, rate, keeping):
        from magswarm.physics import b_max

        pg, ui, s, d = self.pg, self.ui, self.screen, self.director
        sc = ui.scale
        x, w = self.panel_x, self.panel_w
        y = int(22 * sc)
        pad = int(16 * sc)
        t = ui.text("M.A.G.N.E.T.O.", 40, TEXT, True)
        s.blit(t, (x, y))
        y += t.get_height() - int(4 * sc)
        t = ui.text("Magnetic Agents Gathered & Navigated by Experience-Trained Operators", 13, DIM)
        if t.get_width() > w:
            t = pg.transform.smoothscale(t, (w, int(t.get_height() * w / t.get_width())))
        s.blit(t, (x, y))
        y += t.get_height() + int(14 * sc)

        # scenario tabs
        tw = (w - 2 * int(8 * sc)) // 3
        for i, key in enumerate(ORDER):
            active = key == d.key
            r = pg.Rect(x + i * (tw + int(8 * sc)), y, tw, int(34 * sc))
            pg.draw.rect(s, RL_COLOR if active else CARD, r, border_radius=int(17 * sc))
            if not active:
                pg.draw.rect(s, CARD_EDGE, r, width=1, border_radius=int(17 * sc))
            t = ui.text(f"{i + 1}  {d.spec(key).title}", 15, BG if active else DIM, True)
            s.blit(t, t.get_rect(center=r.center))
        y += int(34 * sc) + int(12 * sc)

        # who drives
        lead = d.scenes[0]
        for k, sc_ in enumerate(d.scenes):
            pg.draw.circle(s, sc_.controller.color, (x + int(6 * sc), y + int(11 * sc)), int(5 * sc))
            t = ui.text(sc_.controller.label, 18, TEXT, True)
            s.blit(t, (x + int(18 * sc), y))
            t2 = ui.text(sc_.controller.detail, 13, DIM)
            s.blit(t2, (x + int(26 * sc) + t.get_width(), y + int(4 * sc)))
            y += int(26 * sc)
        if d.key in self.missing:
            t = ui.text("Falta la política: corre el controlador manual", 13, MANUAL_COLOR)
            s.blit(t, (x, y))
            y += int(20 * sc)
        y += int(6 * sc)

        # clock and speed slider
        top = int(118 * sc)
        h = top + int(56 * sc)
        self.card(x, y, w, h)
        speed = self.speed
        if self.paused:
            badge, bcol = "PAUSA", MANUAL_COLOR
        elif speed == 1.0:
            badge, bcol = "TIEMPO REAL  ×1", RL_COLOR
        elif speed < 1.0:
            badge, bcol = f"CÁMARA LENTA  ×{fmt_speed(speed)}", SLOW_COLOR
        else:
            badge, bcol = f"CÁMARA RÁPIDA  ×{fmt_speed(speed)}", FAST_COLOR
        t = ui.text(badge, 14, bcol, True)
        s.blit(t, (x + pad, y + pad))
        if not self.paused:  # red when this computer cannot keep up with the speed asked for
            meas = ui.text(f"medido ×{rate:.2f}".replace(".", ","), 13, DIM if keeping > 0.95 else NORTH)
            s.blit(meas, (x + w - pad - meas.get_width(), y + pad))
        cols = len(d.scenes)
        cw = (w - 2 * pad) // cols
        for k, sc_ in enumerate(d.scenes):
            cx = x + pad + k * cw
            tt = sc_.reached_at if sc_.reached_at is not None else sc_.goal_time
            col = GOAL if sc_.reached_at is not None else (MANUAL_COLOR if sc_.recorded else TEXT)
            t = ui.text(f"{tt:5.2f} s".replace(".", ","), 46 if cols == 1 else 36, col, True)
            s.blit(t, (cx, y + int(34 * sc)))
            if sc_.reached_at is not None:
                status = "¡logrado! sosteniendo"
            elif sc_.recorded:
                status = "no llegó en 15 s"
            else:
                status = "en camino al objetivo"
            if cols > 1:
                status = f"{sc_.controller.name}: {status}"
            t = ui.text(status, 13, DIM)
            s.blit(t, (cx, y + top - pad - t.get_height()))
        knob = int(9 * sc)
        x0, x1 = x + pad + knob, x + w - pad - knob
        ty, th = y + top + int(6 * sc), max(4, int(6 * sc))
        pg.draw.rect(s, (40, 45, 60), (x0, ty - th // 2, x1 - x0, th), border_radius=th // 2)
        kx = int(x0 + speed_to_u(speed) * (x1 - x0))
        ux = int(x0 + speed_to_u(1.0) * (x1 - x0))
        if kx != ux:  # filled from real time to the knob
            pg.draw.rect(s, bcol, (min(kx, ux), ty - th // 2, abs(kx - ux), th), border_radius=th // 2)
        for m in SPEED_MARKS:
            mx = int(x0 + speed_to_u(m) * (x1 - x0))
            pg.draw.line(s, DIM if m == 1.0 else FAINT, (mx, ty + th), (mx, ty + th + int(4 * sc)))
            col = TEXT if m == speed else (DIM if m == 1.0 else FAINT)
            lab = ui.text(f"×{fmt_speed(m)}", 12, col, m == 1.0)
            s.blit(lab, lab.get_rect(midtop=(mx, ty + th + int(6 * sc))))
        pg.draw.circle(s, bcol, (kx, ty), knob + (int(2 * sc) if self.dragging else 0))
        pg.draw.circle(s, TEXT, (kx, ty), max(2, int(knob * 0.4)))
        self.slider = (x0, x1, ty, pg.Rect(x + pad, ty - int(16 * sc), w - 2 * pad, int(44 * sc)))
        y += h + int(12 * sc)

        # robots slider: any count in any scenario, whatever the policy was trained with
        n_now = self.n_pending if self.n_pending is not None else d.n[d.key]
        n_train = SPECS[d.key].n
        off = n_now != n_train
        h = pad + int(20 * sc) + int(40 * sc)
        self.card(x, y, w, h)
        t = ui.text("Robots", 14, DIM)
        s.blit(t, (x + pad, y + pad - int(4 * sc)))
        t = ui.text(str(n_now), 18, MANUAL_COLOR if off else TEXT, True)
        s.blit(t, (x + pad + int(64 * sc), y + pad - int(7 * sc)))
        note = (f"política entrenada con {n_train}" + (f": con {n_now} no se evaluó" if off else "")
                if lead.controller.learned else "controlador manual")
        t = ui.text(note, 13, MANUAL_COLOR if off and lead.controller.learned else DIM)
        s.blit(t, (x + w - pad - t.get_width(), y + pad - int(4 * sc)))
        x0, x1 = x + pad + knob, x + w - pad - knob
        ty = y + pad + int(28 * sc)
        pos_n = lambda n: int(x0 + (n - ROBOTS_MIN) / (ROBOTS_MAX - ROBOTS_MIN) * (x1 - x0))
        pg.draw.rect(s, (40, 45, 60), (x0, ty - th // 2, x1 - x0, th), border_radius=th // 2)
        kx, tx_ = pos_n(n_now), pos_n(n_train)
        ncol = MANUAL_COLOR if off else RL_COLOR
        if kx != tx_:
            pg.draw.rect(s, ncol, (min(kx, tx_), ty - th // 2, abs(kx - tx_), th), border_radius=th // 2)
        for m in ROBOTS_MARKS:
            mx = pos_n(m)
            pg.draw.line(s, FAINT, (mx, ty + th), (mx, ty + th + int(4 * sc)))
            lab = ui.text(str(m), 12, TEXT if m == n_now else FAINT)
            s.blit(lab, lab.get_rect(midtop=(mx, ty + th + int(6 * sc))))
        pg.draw.line(s, RL_COLOR, (tx_, ty - int(9 * sc)), (tx_, ty + int(9 * sc)), max(2, int(2 * sc)))  # trained N
        pg.draw.circle(s, ncol, (kx, ty), knob + (int(2 * sc) if self.ndragging else 0))
        pg.draw.circle(s, TEXT, (kx, ty), max(2, int(knob * 0.4)))
        self.nslider = (x0, x1, ty, pg.Rect(x + pad, ty - int(16 * sc), w - 2 * pad, int(40 * sc)))
        y += h + int(12 * sc)

        # actuator
        st = lead.cur
        p = self.params
        rows = [
            ("Motor", f"{st['freq']:.1f} Hz horario".replace(".", ","), st["freq"] / p.freq_max, NORTH),
            ("Campo", f"{b_max(st['gap'], p):.0f} mT · imanes a {st['gap']:.0f} mm",
             b_max(st["gap"], p) / b_max(p.gap_range[0], p), FLAT),
            ("Mesa", f"{np.linalg.norm(st['vel'][:2]):.0f} mm/s", np.linalg.norm(st["vel"][:2]) / 28.3, RL_COLOR),
            ("Enjambre" if lead.spec.task == "gather" else "Robot", f"{lead.swarm_speed:.0f} mm/s",
             lead.swarm_speed / 60.0, ROBOT_GLOW),
        ]
        h = pad + int(20 * sc) + len(rows) * int(34 * sc) + int(6 * sc)
        self.card(x, y, w, h)
        s.blit(ui.text(f"Actuador y robots · {lead.controller.label}", 13, DIM), (x + pad, y + pad - int(4 * sc)))
        yy = y + pad + int(20 * sc)
        for name, value, frac, col in rows:
            s.blit(ui.text(name, 14, DIM), (x + pad, yy))
            t = ui.text(value, 14, TEXT, True)
            s.blit(t, (x + w - pad - t.get_width(), yy))
            self.bar(x + pad, yy + int(20 * sc), w - 2 * pad, int(6 * sc), frac, col)
            yy += int(34 * sc)
        y += h + int(12 * sc)

        # policy output
        names = ("motor", "mesa x", "mesa y", "acercar")
        h = pad + int(18 * sc) + 4 * int(18 * sc) + int(8 * sc)
        self.card(x, y, w, h)
        s.blit(ui.text(f"Acción de {lead.controller.label} (20 por segundo)", 13, DIM), (x + pad, y + pad - int(4 * sc)))
        yy = y + pad + int(18 * sc)
        for i, name in enumerate(names):
            s.blit(ui.text(name, 13, DIM), (x + pad, yy - int(3 * sc)))
            self.bar(x + pad + int(70 * sc), yy + int(2 * sc), w - 2 * pad - int(70 * sc), int(7 * sc),
                     float(lead.action[i]), lead.controller.color, signed=True)
            yy += int(18 * sc)
        y += h + int(12 * sc)

        # results
        hints = ["1 2 3 escenario · clic objetivo · rueda radio", "deslizador, [ ]  o  AvPág/RePág: robots (1 a 30)", "M manual · P PPO · C carrera · A recorrido automático",
                 "← → velocidad · S tiempo real · espacio pausa", "N nuevo · B campo · T estelas · V torque · D otro monitor",
                 "F11 ventana / pantalla completa · Esc salir"]
        hint_h = len(hints) * int(17 * sc) + int(8 * sc)
        avail = self.screen.get_height() - y - hint_h - int(16 * sc)
        row_h = int(22 * sc)
        n_rows = max(0, (avail - pad - int(22 * sc)) // row_h)
        if n_rows > 0:
            h = pad + int(22 * sc) + n_rows * row_h
            self.card(x, y, w, h)
            mine = [r for r in self.results_for(d.key)]
            title = f"Objetivos en {d.spec(d.key).title}"
            for lab in sorted({r["short"] for r in mine}):
                ts = [r["time"] for r in mine if r["short"] == lab and r["time"] is not None]
                if ts:
                    title += f"  ·  {lab} {np.mean(ts):.2f} s".replace(".", ",")
            s.blit(ui.text(title, 13, DIM), (x + pad, y + pad - int(4 * sc)))
            yy = y + pad + int(20 * sc)
            label_w = int(92 * sc)
            for r in mine[-n_rows:][::-1]:
                s.blit(ui.text(r["short"], 13, r["color"], True), (x + pad, yy))
                bx, bw = x + pad + label_w, w - 2 * pad - label_w - int(64 * sc)
                if r["time"] is None:
                    self.bar(bx, yy + int(6 * sc), bw, int(7 * sc), 1.0, (90, 60, 50))
                    t = ui.text("15 s ✗", 13, MANUAL_COLOR)
                else:
                    self.bar(bx, yy + int(6 * sc), bw, int(7 * sc), r["time"] / 8.0, r["color"])
                    t = ui.text(f"{r['time']:.2f} s".replace(".", ","), 13, TEXT)
                s.blit(t, (x + w - pad - t.get_width(), yy))
                yy += row_h
            y += h
        yy = self.screen.get_height() - hint_h
        auto = "recorrido automático ON" if d.auto else ""
        for i, line in enumerate(hints):
            s.blit(ui.text(line, 13, FAINT), (x, yy + i * int(17 * sc)))
        if auto:
            t = ui.text(auto, 13, RL_COLOR)
            s.blit(t, (x + w - t.get_width(), yy - int(20 * sc)))

    def results_for(self, key):
        n = self.director.spec(key).n
        return [r for r in self.director.results if r["key"] == key and r["n"] == n]

    def draw_headers(self):
        d, ui = self.director, self.ui
        if len(self.views) < 2:
            return
        for v, sc_ in zip(self.views, d.scenes):
            t = ui.text(sc_.controller.label, 20, sc_.controller.color, True)
            self.screen.blit(t, (v.rect.x, v.rect.y - t.get_height() - int(10 * ui.scale)))

    def draw_banner(self, wall):
        key, t0 = self.banner
        age = wall - t0
        if key is None or age > 2.6:
            return
        a = min(1.0, age / 0.25, (2.6 - age) / 0.6)
        ui, pg = self.ui, self.pg
        left, right = self.views[0].rect.left, self.views[-1].rect.right
        top = self.views[0].rect.top
        title = self.director.spec(key).title + ("  ·  SAC + HER vs. manual" if self.director.race else "")
        t1 = ui.text(title, 40, TEXT, True).copy()
        t2 = ui.text(self.director.spec(key).subtitle, 17, DIM).copy()
        h = t1.get_height() + t2.get_height() + int(22 * ui.scale)
        band = pg.Surface((right - left, h), pg.SRCALPHA)
        band.fill((8, 10, 15, int(200 * a)))
        self.screen.blit(band, (left, top))
        for t in (t1, t2):
            t.set_alpha(int(255 * a))
        cx = (left + right) // 2
        self.screen.blit(t1, t1.get_rect(midtop=(cx, top + int(8 * ui.scale))))
        self.screen.blit(t2, t2.get_rect(midtop=(cx, top + int(8 * ui.scale) + t1.get_height())))

    # ---- loop ----
    def frame(self, wall, alpha, rate, keeping):
        d = self.director
        if self.layout_for != (len(d.scenes), *self.screen.get_size()):
            self.layout()
        self.consume_events(wall)
        self.screen.fill(BG)
        self.pg.draw.rect(self.screen, PANEL, (self.panel_x - int(12 * self.ui.scale), 0,
                                               self.screen.get_width(), self.screen.get_height()))
        self.opts["speed"] = self.speed
        for v, sc_ in zip(self.views, d.scenes):
            v.draw(self.screen, sc_, alpha, self.opts, wall)
        self.draw_headers()
        self.draw_banner(wall)
        self.draw_panel(wall, rate, keeping)
        self.update_cursor()

    def run(self):
        pg, d = self.pg, self.director
        clock = pg.time.Clock()
        dt = self.params.control_dt
        acc, last = 0.0, time.perf_counter()
        headless = self.args.seconds is not None
        fake_wall = 0.0
        stats = dict(steps=0, step_s=0.0, frames=0, frame_s=0.0)
        while True:
            for ev in pg.event.get():
                if not self.handle(ev, fake_wall if headless else time.perf_counter()):
                    return
            now = time.perf_counter()
            real_dt = 1 / 60 if headless else now - last
            wall_dt = min(real_dt, 0.25)
            last = now
            fake_wall += wall_dt
            wall = fake_wall if headless else now
            speed = self.speed
            if not self.paused:
                acc += wall_dt * speed
            n = 0
            t0 = time.perf_counter()
            max_n = max(6, math.ceil(6 * speed))
            while acc >= dt and n < max_n:
                if n and not headless and time.perf_counter() - t0 > STEP_BUDGET_S:
                    break
                d.tick()
                acc -= dt
                n += 1
            lost = (real_dt - wall_dt) * speed  # simulated time this frame never ran (long stall, backlog)
            if acc >= dt:
                lost += acc - acc % dt
                acc %= dt  # this computer cannot keep up: drop the backlog instead of spiralling
            stats["steps"] += n
            stats["step_s"] += time.perf_counter() - t0
            if not self.paused:  # (wall time, simulated time asked for, simulated time that ran)
                self.factor_hist.append((wall, real_dt, real_dt * speed, real_dt * speed - lost))
            while self.factor_hist and wall - self.factor_hist[0][0] > 1.5:
                self.factor_hist.popleft()
            span = sum(h[1] for h in self.factor_hist)
            want = sum(h[2] for h in self.factor_hist)
            got = sum(h[3] for h in self.factor_hist)
            rate = got / span if span > 0 else speed
            keeping = got / want if want > 0 else 1.0
            t1 = time.perf_counter()
            self.frame(wall, min(acc / dt, 1.0), rate, keeping)
            pg.display.flip()
            stats["frames"] += 1
            stats["frame_s"] += time.perf_counter() - t1
            if headless:
                if fake_wall >= self.args.seconds:
                    if self.args.screenshot:
                        pg.image.save(self.screen, self.args.screenshot)
                    print(f"[bench] {stats['steps']} control steps, {1000 * stats['step_s'] / max(1, stats['steps']):.1f}"
                          f" ms each; {stats['frames']} frames, {1000 * stats['frame_s'] / max(1, stats['frames']):.1f}"
                          f" ms each; one second at 60 fps costs {(stats['step_s'] + stats['frame_s']) / fake_wall:.2f} s"
                          " of this computer (< 1: real time holds at 60 fps)", flush=True)
                    return
            else:
                clock.tick(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reach-model", dest="reach_model", help="SB3 SAC checkpoint for Reach")
    ap.add_argument("--gather3-model", dest="gather3_model", help="SB3 SAC checkpoint for Gather with 3 robots")
    ap.add_argument("--gather5-model", dest="gather5_model", help="SB3 SAC checkpoint for Gather with 5 robots")
    ap.add_argument("--start", choices=list(SPECS), help="start on one scenario (default: automatic tour)")
    ap.add_argument("--robots", type=int,
                    help=f"robots in the --start scenario (else in Juntar 5), {ROBOTS_MIN} to {ROBOTS_MAX}; "
                         "the slider or [ ] change it while running")
    ap.add_argument("--race", action="store_true", help="with --start: race against the hand-written controller")
    ap.add_argument("--display", type=int, default=0, help="monitor to open on (0 = primary; D cycles them)")
    ap.add_argument("--windowed", action="store_true", help="open in a window instead of full screen (F11 toggles)")
    ap.add_argument("--size", help="window size with --windowed, e.g. 1600x900 (default: 85%% x 80%% of the monitor)")
    ap.add_argument("--seed", type=int, help="first layout seed (default: a new one every run, printed at start)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help=f"starting speed, {SPEED_MIN:g} to {SPEED_MAX:g} (1 = real time; the slider changes it)")
    ap.add_argument("--torque", action="store_true", help="start with the torque view on (V toggles it)")
    ap.add_argument("--seconds", type=float, help="headless check: simulate this many seconds of wall clock and quit")
    ap.add_argument("--screenshot", help="with --seconds: save the last frame here")
    args = ap.parse_args()
    if args.seed is None:
        args.seed = int(np.random.SeedSequence().entropy % 1_000_000)
    print(f"[demo] seed {args.seed} (repeat this run with --seed {args.seed})", flush=True)
    if args.seconds is not None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        args.size = args.size or "1600x900"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    App(args).run()


if __name__ == "__main__":
    main()
