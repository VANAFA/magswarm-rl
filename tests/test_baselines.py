"""The scripted baselines do their job: they are the floor any RL policy has to beat."""

import numpy as np

from magswarm.baselines import BASELINES
from magswarm.env import make_env


def run(task, seed, n, steps):
    env = make_env(task, n_particles=n, max_steps=steps)
    env.reset(seed=seed)
    start = dict(env.last_info)
    for _ in range(steps):
        _, _, term, trunc, info = env.step(BASELINES[task](env))
        if term or trunc:
            break
    return start, info


def test_reach_baseline_rolls_the_robot_to_the_goal():
    assert all(run("reach", seed, 1, 300)[1]["is_success"] for seed in range(5))


def test_gather_baseline_brings_robots_in():
    start, end = run("gather", 0, 10, 300)
    assert end["fraction_inside"] > start["fraction_inside"] + 0.3
