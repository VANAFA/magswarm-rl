"""Scripted, non-RL controllers (proposal section 7) for the fixed spinning magnets. They read the true
simulator state, so they are reference points, not policies under the agent's observation."""

from __future__ import annotations

import numpy as np

from magswarm.env import MagSwarmEnv
from magswarm.physics import field_tensor


def roll_action(env: MagSwarmEnv, point: np.ndarray, direction: np.ndarray, rate: float = 1.0) -> np.ndarray:
    """Spin the magnet nearest ``point`` so that a robot there rolls along ``direction``; the other is off.

    Rolling along ``d`` needs the robot to turn about ``e = z x d``. A dipole gives ``B = T m`` with ``T``
    symmetric, so the field there turns about ``T^-1 Omega``: the shaft must point along ``T e``.
    """
    st = env.state
    k = int(np.argmin(np.linalg.norm(st.source_pos - point, axis=1)))
    d = direction / max(np.linalg.norm(direction), 1e-9)
    shaft = field_tensor(point, st.source_pos[k]) @ np.array([-d[1], d[0], 0.0])
    action = np.zeros(4 * st.source_pos.shape[0])
    action[3::4] = -1.0  # all off ...
    action[4 * k:4 * k + 3] = rate * shaft / max(np.linalg.norm(shaft), 1e-12)
    action[4 * k + 3] = 1.0  # ... but the one doing the work
    return action


def reach_baseline(env: MagSwarmEnv) -> np.ndarray:
    """N0: roll particle 0 straight at the goal."""
    p = env.state.particle_pos[0]
    return roll_action(env, p, env.goal[:2] - p)


def gather_baseline(env: MagSwarmEnv) -> np.ndarray:
    """N2: roll the particle nearest the goal among those outside half its radius towards the centre.
    Every robot near that magnet feels the same field, so this is a weak floor (20% success, N = 10)."""
    st, centre = env.state, env.goal[:2]
    d = np.linalg.norm(st.particle_pos - centre, axis=1)
    out = np.flatnonzero(d > 0.5 * env.goal[2])
    if not len(out):
        return roll_action(env, centre, np.ones(2), rate=0.0)  # all in: hold still
    p = st.particle_pos[out[np.argmin(d[out])]]
    return roll_action(env, p, centre - p)


BASELINES = {"reach": reach_baseline, "gather": gather_baseline}
