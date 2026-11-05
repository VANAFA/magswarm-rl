"""Task specifications: goal sampling, reward, success and metrics, injected into ``MagSwarmEnv``.

A ``TaskSpec`` never touches Gymnasium. Rewards are functions of ``(achieved_goal, desired_goal)``
only, vectorised over a leading batch dimension, which is what Hindsight Experience Replay needs.
Stage 04 adds the remaining tasks (sort, shape, transport) here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from magswarm.physics import PhysicsParams, SimState

Array = np.ndarray


@dataclass
class GoalGeometry:
    """What the renderer / image observation need to draw the goal, independent of the task."""

    kind: str  # "point" | "circle"
    center: Array  # (2,)
    radius: float = 0.0


class TaskSpec:
    """Interface. Subclasses override everything below ``goal_dim``."""

    name: str = "base"
    goal_dim: int = 0
    goal_low: Array
    goal_high: Array

    # ---- episode setup ----
    def init_particles(self, rng: np.random.Generator, params: PhysicsParams, n: int) -> Tuple[Array, Array]:
        """Initial particle positions (N, 2) and relative sizes (N,). Default: uniform, size 1, no overlap."""
        pos = sample_non_overlapping(rng, params, n, margin=1.0)
        return pos, np.ones(n)

    def init_sources(self, rng: np.random.Generator, params: PhysicsParams) -> Tuple[Array, Array]:
        """Initial magnet moment directions (K, 3) and strengths (K,). Default: north up, switched off."""
        return np.tile([0.0, 0.0, 1.0], (params.n_sources, 1)), np.zeros(params.n_sources)

    def sample_goal(self, rng: np.random.Generator, state: SimState, params: PhysicsParams) -> Array:
        raise NotImplementedError

    # ---- goal-conditioned API ----
    def achieved_goal(self, state: SimState) -> Array:
        raise NotImplementedError

    def compute_reward(self, achieved: Array, desired: Array) -> Array:
        """Batched reward, shape (B,). Must be a pure function of its arguments."""
        raise NotImplementedError

    def is_success(self, achieved: Array, desired: Array) -> Array:
        raise NotImplementedError

    def metrics(self, state: SimState, goal: Array) -> Dict[str, float]:
        """Raw metrics for evaluation, computed independently of the reward."""
        return {}

    def goal_geometry(self, goal: Array) -> GoalGeometry:
        raise NotImplementedError


def sample_non_overlapping(rng: np.random.Generator, params: PhysicsParams, n: int, margin: float,
                           sizes: Optional[Array] = None, max_tries: int = 2000) -> Array:
    """Rejection-sample ``n`` particle centres on the table that do not overlap each other."""
    sizes = np.ones(n) if sizes is None else sizes
    radii = params.particle_radius * sizes
    pos = np.empty((n, 2))
    for i in range(n):
        for _ in range(max_tries):
            p = rng.uniform(margin, params.table_size - margin, size=2)
            if i == 0 or np.all(np.linalg.norm(pos[:i] - p, axis=1) > radii[:i] + radii[i] + 0.02):
                pos[i] = p
                break
        else:  # table too crowded: accept the overlap, the contact force will sort it out
            pos[i] = p
    return pos


# --------------------------------------------------------------------------------------------------
# N0 — Reach: bring particle 0 to a target point
# --------------------------------------------------------------------------------------------------


class ReachTask(TaskSpec):
    """Move one particle (index 0) to a random point. Dense: ``-distance``; sparse: ``-(d > tol)``.

    ``success_bonus`` is added to the dense reward on success.
    """

    name = "reach"
    goal_dim = 2

    def __init__(self, params: PhysicsParams, tolerance: float = 0.25, sparse: bool = False,
                 success_bonus: float = 1.0, margin: float = 1.0):
        self.tolerance = float(tolerance)
        self.sparse = bool(sparse)
        self.success_bonus = float(success_bonus)
        self.margin = float(margin)
        self.goal_low = np.zeros(2)
        self.goal_high = np.full(2, params.table_size)

    def sample_goal(self, rng, state, params):
        for _ in range(100):
            g = rng.uniform(self.margin, params.table_size - self.margin, size=2)
            if np.linalg.norm(g - state.particle_pos[0]) > 2.0 * self.tolerance:
                return g
        return g

    def achieved_goal(self, state):
        return state.particle_pos[0].copy()

    def compute_reward(self, achieved, desired):
        d = np.linalg.norm(np.asarray(achieved) - np.asarray(desired), axis=-1)
        if self.sparse:
            return -(d > self.tolerance).astype(np.float64)
        return -d + self.success_bonus * (d <= self.tolerance)

    def is_success(self, achieved, desired):
        d = np.linalg.norm(np.asarray(achieved) - np.asarray(desired), axis=-1)
        return d <= self.tolerance

    def metrics(self, state, goal):
        return {"distance": float(np.linalg.norm(state.particle_pos[0] - goal))}

    def goal_geometry(self, goal):
        return GoalGeometry("point", np.asarray(goal), self.tolerance)


# --------------------------------------------------------------------------------------------------
# N2 — Gather: bring the whole swarm inside a target circle
# --------------------------------------------------------------------------------------------------


class GatherTask(TaskSpec):
    """All particles inside a circle ``(cx, cy, R)``.

    ``achieved_goal = (centroid_x, centroid_y, rms_spread)`` and ``desired_goal = (cx, cy, R)`` so that
    the reward stays a function of the two goals: ``-|centroid - c| - max(0, spread - R/2)``,
    plus ``success_bonus`` when all particles are inside. The fraction inside is reported in ``metrics``.
    """

    name = "gather"
    goal_dim = 3

    def __init__(self, params: PhysicsParams, radius: Tuple[float, float] = (0.8, 1.2),
                 success_bonus: float = 1.0, margin: float = 1.2):
        self.radius_range = radius
        self.success_bonus = float(success_bonus)
        self.margin = float(margin)
        self.goal_low = np.array([0.0, 0.0, radius[0]])
        self.goal_high = np.array([params.table_size, params.table_size, radius[1]])

    def sample_goal(self, rng, state, params):
        c = rng.uniform(self.margin, params.table_size - self.margin, size=2)
        r = rng.uniform(*self.radius_range)
        return np.array([c[0], c[1], r])

    def achieved_goal(self, state):
        c = state.particle_pos.mean(axis=0)
        spread = np.sqrt(np.mean(np.sum((state.particle_pos - c) ** 2, axis=-1)))
        return np.array([c[0], c[1], spread])

    def compute_reward(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        d = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
        excess = np.maximum(0.0, achieved[..., 2] - 0.5 * desired[..., 2])
        return -d - excess + self.success_bonus * self.is_success(achieved, desired)

    def is_success(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        d = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
        return (d <= 0.25 * desired[..., 2]) & (achieved[..., 2] <= 0.5 * desired[..., 2])

    def metrics(self, state, goal):
        inside = np.linalg.norm(state.particle_pos - goal[:2], axis=-1) <= goal[2]
        c = state.particle_pos.mean(axis=0)
        return {
            "fraction_inside": float(inside.mean()),
            "centroid_distance": float(np.linalg.norm(c - goal[:2])),
            "spread": float(np.sqrt(np.mean(np.sum((state.particle_pos - c) ** 2, axis=-1)))),
        }

    def goal_geometry(self, goal):
        return GoalGeometry("circle", np.asarray(goal[:2]), float(goal[2]))
