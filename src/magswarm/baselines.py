"""Scripted, non-RL controllers (proposal section 7) for the paper's actuator. They read the true simulator
state, so they are reference points, not policies under the agent's observation.

Both use orbital dragging as in the paper: motor stopped, magnets as close as they go, and the stage
carries the nearer magnet so the gradient pulls a robot along. They go through ``env.step``, so the motor
and the stage obey the same limits as the agent.
"""

from __future__ import annotations

import numpy as np

from magswarm.env import MagSwarmEnv
from magswarm.physics import magnet_centres


def drag_action(env: MagSwarmEnv, point: np.ndarray, target: np.ndarray, lead: float = 6.0,
                gain: float = 3.0) -> np.ndarray:
    """Bring the magnet nearest ``point`` to ``lead`` mm ahead of it on the way to ``target``: whatever sits at
    ``point`` gets dragged towards ``target``. Action: motor stopped, stage velocity, full approach."""
    p = env.physics
    mc = magnet_centres(env.world.rig, p)
    k = int(np.argmin(np.linalg.norm(mc - point, axis=1)))
    d = target - point
    dist = float(np.linalg.norm(d))
    aim = target if dist < lead else point + lead * d / dist
    v = gain * (aim - mc[k]) / p.stage_speed_xy
    return np.array([-1.0, *np.clip(v, -1.0, 1.0), 1.0])


def reach_baseline(env: MagSwarmEnv) -> np.ndarray:
    """N0: drag particle 0 straight to the goal."""
    return drag_action(env, env.world.pos[0], env.goal[:2])


def gather_baseline(env: MagSwarmEnv) -> np.ndarray:
    """N2: drag the robot nearest the goal among those outside half its radius into the centre; once all are
    in, park the nearer magnet on the centre. Every robot near that magnet follows it too, and the other
    magnet, 59 mm away, pulls its own share: this is a weak floor."""
    pos, centre = env.world.pos, env.goal[:2]
    d = np.linalg.norm(pos - centre, axis=1)
    out = np.flatnonzero(d > 0.5 * env.goal[2])
    if not len(out):
        return drag_action(env, centre, centre)
    p = pos[out[np.argmin(d[out])]]
    return drag_action(env, p, centre)


BASELINES = {"reach": reach_baseline, "gather": gather_baseline}
