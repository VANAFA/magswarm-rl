"""Task specifications: goal sampling, reward, success and metrics, injected into ``MagSwarmEnv``.

A ``TaskSpec`` never touches Gymnasium. Rewards are functions of ``(achieved_goal, desired_goal)`` only,
vectorised over a leading batch dimension, which is what Hindsight Experience Replay needs: a relabelled
goal (an achieved goal used as the desired one) must count as a success. Units: mm.
Stage 04 adds the remaining tasks (sort, shape, transport) here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from magswarm.physics import PhysicsParams, Rig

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
    def init_robots(self, rng: np.random.Generator, params: PhysicsParams, n: int) -> Tuple[Array, Array]:
        """Initial robot positions (N, 2) and headings (N,): scattered over the workspace, lying flat."""
        return sample_non_overlapping(rng, params, n, margin=10.0), rng.uniform(0.0, 2 * np.pi, n)

    def init_rig(self, rng: np.random.Generator, params: PhysicsParams) -> Rig:
        """Initial actuator: shaft centred, magnets as far as they go (weakest field), motor stopped, bar at a
        random angle."""
        return Rig(np.full(2, params.table_size / 2), params.gap_range[1], angle=float(rng.uniform(0, 2 * np.pi)))

    def sample_goal(self, rng: np.random.Generator, pos: Array, params: PhysicsParams) -> Array:
        raise NotImplementedError

    # ---- goal-conditioned API ----
    def achieved_goal(self, pos: Array) -> Array:
        raise NotImplementedError

    def compute_reward(self, achieved: Array, desired: Array) -> Array:
        """Batched reward, shape (B,). Must be a pure function of its arguments."""
        raise NotImplementedError

    def is_success(self, achieved: Array, desired: Array) -> Array:
        raise NotImplementedError

    def metrics(self, pos: Array, goal: Array) -> Dict[str, float]:
        """Raw metrics for evaluation, computed independently of the reward."""
        return {}

    def goal_geometry(self, goal: Array) -> GoalGeometry:
        raise NotImplementedError


def sample_non_overlapping(rng: np.random.Generator, params: PhysicsParams, n: int, margin: float,
                           max_tries: int = 2000) -> Array:
    """Rejection-sample ``n`` robot centres at least one robot length apart."""
    gap = params.robot_size[0] * 1.2
    pos = np.empty((n, 2))
    for i in range(n):
        for _ in range(max_tries):
            p = rng.uniform(margin, params.table_size - margin, size=2)
            if i == 0 or np.all(np.linalg.norm(pos[:i] - p, axis=1) > gap):
                pos[i] = p
                break
        else:
            pos[i] = p
    return pos


# --------------------------------------------------------------------------------------------------
# N0 — Reach: bring robot 0 to a target point
# --------------------------------------------------------------------------------------------------


class ReachTask(TaskSpec):
    """Move one robot (index 0) to a random point. Dense: ``-distance / scale``; sparse: ``-(d > tol)``.
    ``success_bonus`` is added to the dense reward on success."""

    name = "reach"
    goal_dim = 2

    def __init__(self, params: PhysicsParams, tolerance: float = 5.0, sparse: bool = False,
                 success_bonus: float = 1.0, margin: float = 20.0, scale: float = 20.0):
        self.tolerance = float(tolerance)
        self.sparse = bool(sparse)
        self.success_bonus = float(success_bonus)
        self.margin = float(margin)
        self.scale = float(scale)
        self.goal_low = np.zeros(2)
        self.goal_high = np.full(2, params.table_size)

    def sample_goal(self, rng, pos, params):
        for _ in range(100):
            g = rng.uniform(self.margin, params.table_size - self.margin, size=2)
            if np.linalg.norm(g - pos[0]) > 2.0 * self.tolerance:
                return g
        return g

    def achieved_goal(self, pos):
        return pos[0].copy()

    def compute_reward(self, achieved, desired):
        d = np.linalg.norm(np.asarray(achieved) - np.asarray(desired), axis=-1)
        if self.sparse:
            return -(d > self.tolerance).astype(np.float64)
        return -d / self.scale + self.success_bonus * (d <= self.tolerance)

    def is_success(self, achieved, desired):
        d = np.linalg.norm(np.asarray(achieved) - np.asarray(desired), axis=-1)
        return d <= self.tolerance

    def metrics(self, pos, goal):
        return {"distance": float(np.linalg.norm(pos[0] - goal))}

    def goal_geometry(self, goal):
        return GoalGeometry("point", np.asarray(goal), self.tolerance)


# --------------------------------------------------------------------------------------------------
# N2 — Gather: bring the whole swarm inside a target circle
# --------------------------------------------------------------------------------------------------


class GatherTask(TaskSpec):
    """All robots inside a circle ``(cx, cy, R)``.

    ``achieved_goal = (centroid_x, centroid_y, 2 rms_spread)``: the third entry is the radius the swarm
    occupies, in the same units as ``R``, so a relabelled goal is reachable (HER). Success: centroid within
    ``R / 4`` of the centre and ``2 spread <= R``. Dense reward: ``-(|c - centre| + max(0, 2 spread - R) / 2) /
    scale``, plus ``success_bonus`` on success; sparse (for HER, as in Reach): ``-(not success)``. The fraction
    inside is reported in ``metrics``.
    """

    name = "gather"
    goal_dim = 3

    def __init__(self, params: PhysicsParams, radius: Tuple[float, float] = (16.0, 24.0),
                 success_bonus: float = 1.0, margin: float = 24.0, scale: float = 20.0, sparse: bool = False):
        self.radius_range = radius
        self.sparse = bool(sparse)
        self.success_bonus = float(success_bonus)
        self.margin = float(margin)
        self.scale = float(scale)
        self.goal_low = np.zeros(3)
        self.goal_high = np.full(3, params.table_size)

    def sample_goal(self, rng, pos, params):
        c = rng.uniform(self.margin, params.table_size - self.margin, size=2)
        r = rng.uniform(*self.radius_range)
        return np.array([c[0], c[1], r])

    def achieved_goal(self, pos):
        c = pos.mean(axis=0)
        spread = np.sqrt(np.mean(np.sum((pos - c) ** 2, axis=-1)))
        return np.array([c[0], c[1], 2.0 * spread])

    def compute_reward(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        if self.sparse:
            return -(~self.is_success(achieved, desired)).astype(np.float64)
        d = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
        excess = 0.5 * np.maximum(0.0, achieved[..., 2] - desired[..., 2])
        return -(d + excess) / self.scale + self.success_bonus * self.is_success(achieved, desired)

    def is_success(self, achieved, desired):
        achieved, desired = np.asarray(achieved), np.asarray(desired)
        d = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
        return (d <= 0.25 * desired[..., 2]) & (achieved[..., 2] <= desired[..., 2])

    def metrics(self, pos, goal):
        inside = np.linalg.norm(pos - goal[:2], axis=-1) <= goal[2]
        c = pos.mean(axis=0)
        return {
            "fraction_inside": float(inside.mean()),
            "centroid_distance": float(np.linalg.norm(c - goal[:2])),
            "spread": float(np.sqrt(np.mean(np.sum((pos - c) ** 2, axis=-1)))),
        }

    def goal_geometry(self, goal):
        return GoalGeometry("circle", np.asarray(goal[:2]), float(goal[2]))
