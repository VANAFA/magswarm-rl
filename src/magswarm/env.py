"""``MagSwarmEnv``: Gymnasium environment for the magnetic table (see ``stages/03_entorno/references``)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from magswarm.physics import (PhysicsParams, SimState, apply_source_action, body_moment, field_on_grid, integrate,
                              rotation_matrices)
from magswarm.tasks import GatherTask, ReachTask, TaskSpec

Array = np.ndarray


class MagSwarmEnv(gym.Env):
    """Two magnets fixed under a table drive ``N`` magnetic microrobots (or soft particles) on top.

    Action ``Box(-1, 1, (4 K,))``: per magnet the shaft spin ``(wx, wy, wz)`` and the strength ``u``.
    The magnets never move; the agent shapes the field by spinning them and setting their strength.

    Observation:
      * ``obs_mode="vector"``: ``Dict(observation, achieved_goal, desired_goal)`` (HER-compatible).
        ``observation`` = magnets (moment direction, u) + particles (pos / L in [-1, 1], padded to
        ``n_max``) + mask, plus each robot's moment direction for ``particle_kind == "permanent"``.
      * ``obs_mode="image"``: ``Box(0, 255, (4, S, S), uint8)`` with channels
        [particles, goal, B_z (128 = 0), in-plane |B|].

    ``info`` carries ``is_success`` and the task metrics, computed independently of the reward.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task: Optional[TaskSpec] = None,
        physics: Optional[PhysicsParams] = None,
        obs_mode: str = "vector",
        n_particles: int = 10,
        n_max: Optional[int] = None,
        max_steps: int = 300,
        substeps: Optional[int] = None,
        render_mode: Optional[str] = None,
        image_size: int = 64,
        energy_penalty: float = 0.0,
        smoothness_penalty: float = 0.0,
        terminate_on_success: bool = True,
        render_options: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.base_physics = physics if physics is not None else PhysicsParams()
        if substeps is not None:
            self.base_physics.substeps = int(substeps)
        self.physics = self.base_physics
        self.task = task if task is not None else ReachTask(self.base_physics)
        if obs_mode not in ("vector", "image"):
            raise ValueError(f"obs_mode must be 'vector' or 'image', got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.n_particles = int(n_particles)
        self.n_max = int(n_max) if n_max is not None else self.n_particles
        if self.n_particles > self.n_max:
            raise ValueError("n_particles cannot exceed n_max")
        self.max_steps = int(max_steps)
        self.image_size = int(image_size)
        self.energy_penalty = float(energy_penalty)
        self.smoothness_penalty = float(smoothness_penalty)
        self.terminate_on_success = bool(terminate_on_success)
        self.render_mode = render_mode
        self.render_options = render_options or {}
        self._renderer = None

        k = self.base_physics.n_sources
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4 * k,), dtype=np.float32)
        goal_low = np.asarray(self.task.goal_low, dtype=np.float32)
        goal_high = np.asarray(self.task.goal_high, dtype=np.float32)
        if obs_mode == "vector":
            obs_dim = 4 * k + 3 * self.n_max
            if self.base_physics.particle_kind == "permanent":
                obs_dim += 3 * self.n_max
            self.observation_space = spaces.Dict(
                {
                    "observation": spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32),
                    "achieved_goal": spaces.Box(goal_low, goal_high, dtype=np.float32),
                    "desired_goal": spaces.Box(goal_low, goal_high, dtype=np.float32),
                }
            )
        else:
            self.observation_space = spaces.Box(0, 255, shape=(4, self.image_size, self.image_size), dtype=np.uint8)

        self.state: Optional[SimState] = None
        self.goal: Optional[Array] = None
        self.step_count = 0
        self.last_action = np.zeros(4 * k, dtype=np.float64)
        self.last_reward = 0.0
        self.last_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        self.physics = self.base_physics.sample(rng)
        for key, value in options.get("physics", {}).items():
            setattr(self.physics, key, value)
        n = int(options.get("n_particles", self.n_particles))
        if n > self.n_max:
            raise ValueError(f"n_particles={n} exceeds n_max={self.n_max}")
        src_dir, src_u = self.task.init_sources(rng, self.physics)
        pos, sizes = self.task.init_particles(rng, self.physics, n)
        if "particle_pos" in options:
            pos = np.asarray(options["particle_pos"], dtype=np.float64)
            n = pos.shape[0]
        if "particle_size" in options:
            sizes = np.asarray(options["particle_size"], dtype=np.float64)
        if "source_dir" in options:
            src_dir = np.asarray(options["source_dir"], dtype=np.float64)
            src_dir = src_dir / np.linalg.norm(src_dir, axis=-1, keepdims=True)
        if "source_u" in options:
            src_u = np.asarray(options["source_u"], dtype=np.float64)
        # robots start lying flat with a random heading
        heading = rng.uniform(0.0, 2 * np.pi, size=n) if self.physics.particle_kind == "permanent" else np.zeros(n)
        rot = rotation_matrices(np.outer(heading, [0.0, 0.0, 1.0]))
        if "particle_rot" in options:
            rot = np.asarray(options["particle_rot"], dtype=np.float64)
        self.state = SimState(self.physics.source_xy, src_dir, src_u, pos, sizes, particle_rot=rot)
        self.goal = (
            np.asarray(options["goal"], dtype=np.float64)
            if "goal" in options
            else self.task.sample_goal(rng, self.state, self.physics)
        )
        self.step_count = 0
        self.last_action[:] = 0.0
        self.last_reward = 0.0
        obs = self._get_obs()
        self.last_info = self._get_info(np.zeros_like(self.last_action))
        if self.render_mode == "human":
            self.render()
        return obs, dict(self.last_info)

    def step(self, action):
        assert self.state is not None, "call reset() first"
        action = np.asarray(action, dtype=np.float64).ravel()
        apply_source_action(self.state, action, self.physics)
        integrate(self.state, self.physics)
        self.step_count += 1

        achieved = self.task.achieved_goal(self.state)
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
            pen = np.array([float(i.get("action_penalty", 0.0)) if isinstance(i, dict) else 0.0 for i in info])
            r = r + pen
        return r.astype(np.float32) if batched else np.float32(r[0])

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from magswarm.render import Renderer

            self._renderer = Renderer(self.physics, mode=self.render_mode, **self.render_options)
        return self._renderer.draw(
            self.state, self.task.goal_geometry(self.goal), self.physics, self.last_info, self.last_action
        )

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------------------------------
    # Observations and info
    # ------------------------------------------------------------------------------------------

    def _get_info(self, action: Array) -> Dict[str, Any]:
        achieved = self.task.achieved_goal(self.state)
        penalty = 0.0
        if self.energy_penalty:
            penalty -= self.energy_penalty * float(np.sum(self.state.source_u**2))
        if self.smoothness_penalty:
            penalty -= self.smoothness_penalty * float(np.sum((action - self.last_action) ** 2))
        info: Dict[str, Any] = {
            "is_success": bool(self.task.is_success(achieved[None], self.goal[None])[0]),
            "action_penalty": penalty,
            "energy": float(np.sum(self.state.source_u**2)),
            "step": self.step_count,
        }
        info.update(self.task.metrics(self.state, self.goal))
        return info

    def _get_obs(self):
        if self.obs_mode == "vector":
            return self._vector_obs()
        return self._image_obs()

    def _vector_obs(self) -> Dict[str, Array]:
        L = self.physics.table_size
        s = self.state
        n = s.n_particles
        parts = np.zeros((self.n_max, 2))
        mask = np.zeros(self.n_max)
        parts[:n] = 2.0 * s.particle_pos / L - 1.0
        mask[:n] = 1.0
        pieces = [s.source_dir.ravel(), s.source_u, parts.ravel(), mask]
        if self.physics.particle_kind == "permanent":
            dirs = np.zeros((self.n_max, 3))
            dirs[:n] = s.particle_rot @ body_moment(self.physics)
            pieces.append(dirs.ravel())
        obs = np.concatenate(pieces).astype(np.float32)
        obs = np.clip(obs, -1.0, 1.0)
        return {
            "observation": obs,
            "achieved_goal": np.clip(self.task.achieved_goal(s), self.task.goal_low, self.task.goal_high).astype(np.float32),
            "desired_goal": np.clip(self.goal, self.task.goal_low, self.task.goal_high).astype(np.float32),
        }

    def _image_obs(self) -> Array:
        S, L = self.image_size, self.physics.table_size
        img = np.zeros((4, S, S), dtype=np.uint8)
        xy, b = field_on_grid(self.state, self.physics, S)  # row = y
        gx, gy = xy[..., 0], xy[..., 1]
        for p, sz in zip(self.state.particle_pos, self.state.particle_size):
            r = max(self.physics.particle_radius * sz, L / S)
            img[0][(gx - p[0]) ** 2 + (gy - p[1]) ** 2 <= r * r] = 255
        g = self.task.goal_geometry(self.goal)
        d2 = (gx - g.center[0]) ** 2 + (gy - g.center[1]) ** 2
        r = max(g.radius, L / S)
        if g.kind == "point":
            img[1][d2 <= r * r] = 255
        else:
            img[1] = np.clip(255 * (1.0 - np.sqrt(d2) / r), 0, 255).astype(np.uint8)
        img[2] = np.clip(128 + 63 * b[..., 2], 0, 255).astype(np.uint8)  # |B| <= 2 per magnet
        img[3] = np.clip(127 * np.linalg.norm(b[..., :2], axis=-1), 0, 255).astype(np.uint8)
        return img

    # ------------------------------------------------------------------------------------------
    # Helpers for demos / baselines
    # ------------------------------------------------------------------------------------------

    def field_grid(self, resolution: int = 64):
        return field_on_grid(self.state, self.physics, resolution)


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
