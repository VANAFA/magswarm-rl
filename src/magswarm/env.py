"""``MagSwarmEnv``: Gymnasium environment for the magnetic table (see ``stages/03_entorno/references``)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from magswarm.physics import PhysicsParams, World, apply_rig_action, b_max, field_on_grid, stage_limits
from magswarm.tasks import GatherTask, ReachTask, TaskSpec

Array = np.ndarray
RIG_OBS = 9  # shaft x, y, gap, cos and sin of the bar angle, frequency, stage velocity x, y, z
V_SCALE = 500.0  # mm/s: robot velocities are divided by this in the observation (orbital dragging ~900)


class MagSwarmEnv(gym.Env):
    """The actuator of Yang et al. 2024 (two opposite magnets on a bar spun clockwise about a vertical shaft,
    on an x/y/z stage) drives ``N`` magnetic microrobots on the workspace. Physics: ``magswarm.physics``.

    Action ``Box(-1, 1, (4,))``: set points of the motor frequency (-1 = stopped, +1 = 15 Hz), the stage
    velocity in x and y, and the approach speed in z (positive = closer = stronger field). The motor and the
    stage reach them within their limits (``PhysicsParams``): the agent commands, it does not teleport.

    Observation ``Dict(observation, achieved_goal, desired_goal)`` (HER-compatible), with ``observation``:
      * ``obs_mode="swarm"`` (default): rig (9 values) + a ``grid x grid`` map of the fraction of robots in
        each cell + the mean robot velocity in each cell. Independent of ``N``: a policy trained on a few
        robots runs on the paper's 200.
      * ``obs_mode="vector"``: rig + per robot position, velocity, moment direction and long axis, padded to
        ``n_max``, plus a mask.
    Everything lies in [-1, 1]. ``info`` carries ``is_success`` and the task metrics.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task: Optional[TaskSpec] = None,
        physics: Optional[PhysicsParams] = None,
        obs_mode: str = "swarm",
        n_particles: int = 10,
        n_max: Optional[int] = None,
        grid: int = 12,
        max_steps: int = 300,
        render_mode: Optional[str] = None,
        energy_penalty: float = 0.0,
        smoothness_penalty: float = 0.0,
        terminate_on_success: bool = True,
        magnetization_angle: Optional[float] = None,
        render_options: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.base_physics = physics if physics is not None else PhysicsParams()
        self.physics = self.base_physics
        self.task = task if task is not None else ReachTask(self.base_physics)
        if obs_mode not in ("swarm", "vector"):
            raise ValueError(f"obs_mode must be 'swarm' or 'vector', got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.n_particles = int(n_particles)
        self.n_max = int(n_max) if n_max is not None else self.n_particles
        if self.n_particles > self.n_max:
            raise ValueError("n_particles cannot exceed n_max")
        self.grid = int(grid)
        self.max_steps = int(max_steps)
        self.energy_penalty = float(energy_penalty)
        self.smoothness_penalty = float(smoothness_penalty)
        self.terminate_on_success = bool(terminate_on_success)
        self.alpha = self.base_physics.magnetization_angle if magnetization_angle is None else magnetization_angle
        self.render_mode = render_mode
        self.render_options = render_options or {}
        self._renderer = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        obs_dim = RIG_OBS + (3 * self.grid**2 if obs_mode == "swarm" else 13 * self.n_max)
        L = self.base_physics.table_size
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32),
            "achieved_goal": spaces.Box(0.0, L, shape=(self.task.goal_dim,), dtype=np.float32),
            "desired_goal": spaces.Box(0.0, L, shape=(self.task.goal_dim,), dtype=np.float32),
        })

        self.world: Optional[World] = None
        self.goal: Optional[Array] = None
        self.step_count = 0
        self.last_action = np.zeros(4, dtype=np.float64)
        self.last_reward = 0.0
        self.last_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        physics = self.base_physics.sample(rng)
        for key, value in options.get("physics", {}).items():
            setattr(physics, key, value)
        n = int(options.get("n_particles", self.n_particles))
        pos, heading = self.task.init_robots(rng, physics, n)
        if "particle_pos" in options:
            pos = np.asarray(options["particle_pos"], dtype=np.float64)
            n = len(pos)
            heading = np.asarray(options.get("heading", rng.uniform(0, 2 * np.pi, n)), dtype=np.float64)
        if n > self.n_max and self.obs_mode == "vector":
            raise ValueError(f"{n} robots exceed n_max={self.n_max}")
        rig = self.task.init_rig(rng, physics)
        if "rig_xy" in options:
            rig.xy = np.asarray(options["rig_xy"], dtype=np.float64)
        for key in ("gap", "angle", "freq"):
            if f"rig_{key}" in options:
                setattr(rig, key, float(options[f"rig_{key}"]))
        rig.xy = np.clip(rig.xy, *stage_limits(physics))
        rig.gap = float(np.clip(rig.gap, *physics.gap_range))
        rig.freq = float(np.clip(rig.freq, 0.0, physics.freq_max))
        rig.cmd[0] = rig.freq  # the motor keeps its initial speed until told otherwise
        # a new MuJoCo world only when the robot count or the physics changed
        if self.world is None or self.world.n != n or self.physics != physics:
            self.world = World(physics, n)
        self.physics = physics
        self.world.reset(pos, heading, options.get("magnetization_angle", self.alpha), rig)
        self.goal = (np.asarray(options["goal"], dtype=np.float64) if "goal" in options
                     else self.task.sample_goal(rng, self.world.pos, physics))
        self.step_count = 0
        self.last_action[:] = 0.0
        self.last_reward = 0.0
        obs = self._get_obs()
        self.last_info = self._get_info(np.zeros(4))
        if self.render_mode == "human":
            self.render()
        return obs, dict(self.last_info)

    def step(self, action):
        assert self.world is not None, "call reset() first"
        action = np.asarray(action, dtype=np.float64).ravel()
        apply_rig_action(self.world.rig, action, self.physics)
        self.world.step()
        self.step_count += 1
        achieved = self.task.achieved_goal(self.world.pos)
        info = self._get_info(action)
        reward = float(self.task.compute_reward(achieved[None], self.goal[None])[0]) + info["action_penalty"]
        terminated = bool(info["is_success"]) and self.terminate_on_success
        truncated = self.step_count >= self.max_steps
        self.last_action = action.copy()
        self.last_reward = reward
        self.last_info = info
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, dict(info)

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Vectorised reward for HER. ``info`` may be a dict or a sequence of dicts with ``action_penalty``."""
        achieved = np.asarray(achieved_goal, dtype=np.float64)
        desired = np.asarray(desired_goal, dtype=np.float64)
        batched = achieved.ndim == 2
        r = self.task.compute_reward(achieved if batched else achieved[None], desired if batched else desired[None])
        if isinstance(info, dict):
            r = r + float(info.get("action_penalty", 0.0))
        elif info is not None:
            r = r + np.array([float(i.get("action_penalty", 0.0)) if isinstance(i, dict) else 0.0 for i in info])
        return r.astype(np.float32) if batched else np.float32(r[0])

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from magswarm.render import Renderer

            self._renderer = Renderer(self.physics, mode=self.render_mode, **self.render_options)
        return self._renderer.draw(self.world, self.task.goal_geometry(self.goal), self.physics, self.last_info,
                                   self.last_action)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------------------------------
    # Observations and info
    # ------------------------------------------------------------------------------------------

    def _get_info(self, action: Array) -> Dict[str, Any]:
        p, rig = self.physics, self.world.rig
        achieved = self.task.achieved_goal(self.world.pos)
        energy = (b_max(rig.gap, p) / b_max(p.gap_range[0], p)) ** 2 + (rig.freq / p.freq_max) ** 2
        penalty = 0.0
        if self.energy_penalty:
            penalty -= self.energy_penalty * energy
        if self.smoothness_penalty:
            penalty -= self.smoothness_penalty * float(np.sum((action - self.last_action) ** 2))
        info: Dict[str, Any] = {
            "is_success": bool(self.task.is_success(achieved[None], self.goal[None])[0]),
            "action_penalty": penalty,
            "energy": float(energy),
            "step": self.step_count,
        }
        info.update(self.task.metrics(self.world.pos, self.goal))
        return info

    def _rig_obs(self) -> Array:
        p, rig = self.physics, self.world.rig
        lo, hi = stage_limits(p)
        g0, g1 = p.gap_range
        return np.concatenate([
            2.0 * (rig.xy - lo) / (hi - lo) - 1.0,
            [2.0 * (rig.gap - g0) / (g1 - g0) - 1.0, np.cos(rig.angle), np.sin(rig.angle), rig.freq / p.freq_max],
            rig.vel / np.array([p.stage_speed_xy, p.stage_speed_xy, p.stage_speed_z]),
        ])

    def _get_obs(self) -> Dict[str, Array]:
        w, L = self.world, self.physics.table_size
        pos, vel = w.pos, w.vel[:, :2] / V_SCALE
        if self.obs_mode == "swarm":
            g = self.grid
            cell = np.clip((pos / L * g).astype(int), 0, g - 1)
            idx = cell[:, 1] * g + cell[:, 0]
            count = np.bincount(idx, minlength=g * g).astype(np.float64)
            vx = np.bincount(idx, weights=vel[:, 0], minlength=g * g) / np.maximum(count, 1)
            vy = np.bincount(idx, weights=vel[:, 1], minlength=g * g) / np.maximum(count, 1)
            body = [2.0 * count / len(pos) - 1.0, vx, vy]
        else:
            n = w.n
            per = np.zeros((self.n_max, 13))
            per[:n, :2] = 2.0 * pos / L - 1.0
            per[:n, 2:4] = vel
            per[:n, 4:7] = w.moment_dirs()
            per[:n, 7:10] = w.rot[:, :, 0]  # long axis
            per[:n, 10] = 2.0 * w.pos3[:, 2] / self.physics.robot_size[0] - 1.0  # height: lying -1, standing ~+1
            per[:n, 11] = 1.0  # mask
            body = [per.ravel()]
        obs = np.clip(np.concatenate([self._rig_obs(), *body]), -1.0, 1.0).astype(np.float32)
        achieved = self.task.achieved_goal(pos)
        return {
            "observation": obs,
            "achieved_goal": np.clip(achieved, 0.0, L).astype(np.float32),
            "desired_goal": np.clip(self.goal, 0.0, L).astype(np.float32),
        }

    # ------------------------------------------------------------------------------------------
    # Helpers for demos / baselines
    # ------------------------------------------------------------------------------------------

    def field_grid(self, resolution: int = 64):
        return field_on_grid(self.world.rig, self.physics, resolution)


def make_env(task: str = "reach", **kwargs) -> MagSwarmEnv:
    """Convenience factory: ``make_env("reach" | "gather", n_particles=..., obs_mode=..., ...)``."""
    physics = kwargs.pop("physics", None) or PhysicsParams()
    task_kwargs = kwargs.pop("task_kwargs", {})
    if task == "reach":
        spec = ReachTask(physics, **task_kwargs)
        kwargs.setdefault("n_particles", 1)
    elif task == "gather":
        spec = GatherTask(physics, **task_kwargs)
        kwargs.setdefault("n_particles", 10)
    else:
        raise ValueError(f"unknown task {task!r}")
    return MagSwarmEnv(task=spec, physics=physics, **kwargs)
