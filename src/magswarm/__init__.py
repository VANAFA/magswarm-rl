"""MagSwarm-RL: a 2D table with movable magnetic sources driving ferromagnetic particles."""

from magswarm.physics import PhysicsParams, SimState
from magswarm.tasks import ReachTask, GatherTask, TaskSpec
from magswarm.env import MagSwarmEnv

__all__ = ["PhysicsParams", "SimState", "TaskSpec", "ReachTask", "GatherTask", "MagSwarmEnv"]
