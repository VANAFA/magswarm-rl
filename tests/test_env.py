"""API tests of ``MagSwarmEnv``: Gymnasium's check_env, spaces, determinism, HER reward, actuator limits."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

from magswarm.env import RIG_OBS, make_env
from magswarm.physics import PhysicsParams


@pytest.mark.parametrize("obs_mode", ["swarm", "vector"])
@pytest.mark.parametrize("task", ["reach", "gather"])
def test_check_env(obs_mode, task):
    env = make_env(task, obs_mode=obs_mode, n_particles=3, n_max=5, max_steps=5)
    check_env(env, skip_render_check=True)
    env.close()


def test_spaces_and_shapes():
    env = make_env("gather", n_particles=5, grid=8)
    obs, info = env.reset(seed=0)
    assert env.action_space.shape == (4,)
    assert obs["observation"].shape == (RIG_OBS + 3 * 64,)
    density = (obs["observation"][RIG_OBS:RIG_OBS + 64] + 1) / 2
    assert np.isclose(density.sum(), 1.0, atol=1e-5)  # fractions of the swarm per cell
    assert obs["desired_goal"].shape == (3,) and "is_success" in info and "fraction_inside" in info
    vec = make_env("gather", obs_mode="vector", n_particles=3, n_max=5)
    obs, _ = vec.reset(seed=0)
    per = obs["observation"][RIG_OBS:].reshape(5, 13)
    assert np.all(per[:3, 11] == 1) and np.all(per[3:] == 0)  # mask and padding
    assert np.allclose(np.linalg.norm(per[:3, 4:7], axis=1), 1.0, atol=1e-5)


def test_swarm_observation_does_not_depend_on_n():
    """Train on a few robots, evaluate on the paper's 200: same observation space."""
    small, big = make_env("gather", n_particles=7), make_env("gather", n_particles=200)
    assert small.observation_space == big.observation_space
    obs, _ = big.reset(seed=0)
    assert big.observation_space.contains(obs)


def test_determinism():
    def rollout(seed):
        env = make_env("gather", n_particles=4, max_steps=8)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        out = [obs["observation"]]
        for _ in range(8):
            obs, *_ = env.step(rng.uniform(-1, 1, 4))
            out.append(obs["observation"])
        return np.stack(out)

    a, b, c = rollout(7), rollout(7), rollout(8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("task, sparse", [("reach", False), ("reach", True), ("gather", False), ("gather", True)])
def test_her_compute_reward_matches_step_reward(task, sparse):
    env = make_env(task, n_particles=4 if task == "gather" else 1, max_steps=6, task_kwargs={"sparse": sparse})
    env.reset(seed=1)
    achieved, desired, rewards, infos = [], [], [], []
    for _ in range(6):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        achieved.append(obs["achieved_goal"]), desired.append(obs["desired_goal"]), rewards.append(r), infos.append(info)
    batch = env.compute_reward(np.stack(achieved), np.stack(desired), infos)
    assert np.allclose(batch, rewards, atol=1e-4)
    # a relabelled goal (the achieved one) is a success: HER can learn from it
    assert np.all(env.task.is_success(np.stack(achieved), np.stack(achieved)))
    if sparse:  # -1 until success, 0 on it: the same success criterion as the dense reward
        assert set(np.unique(batch)) <= {-1.0, 0.0}
        assert np.all(env.compute_reward(np.stack(achieved), np.stack(achieved), infos) == 0.0)


def test_reset_options_are_clipped_to_the_hardware():
    env = make_env("reach")
    obs, _ = env.reset(seed=0, options={"goal": [30.0, 40.0], "physics": {"friction": 0.5},
                                        "particle_pos": [[80.0, 80.0]], "rig_xy": [20.0, 999.0], "rig_gap": 5.0,
                                        "rig_freq": 99.0})
    assert np.allclose(obs["desired_goal"], [30.0, 40.0])
    assert env.physics.friction == 0.5 and env.base_physics.friction != 0.5
    assert np.allclose(env.world.pos[0], [80.0, 80.0], atol=0.05)
    rig = env.world.rig
    assert np.allclose(rig.xy, [20.0, 120.0]) and rig.gap == env.physics.gap_range[0] and rig.freq == 15.0


def test_success_terminates_reach():
    env = make_env("reach", max_steps=50)
    env.reset(seed=0, options={"goal": [80.0, 80.0], "particle_pos": [[80.5, 80.0]]})
    _, r, term, _, info = env.step(-np.ones(4))
    assert info["is_success"] and term and r > 0


def test_actuator_limits_hold_under_random_actions():
    env = make_env("gather", n_particles=3, max_steps=60)
    env.reset(seed=0)
    p, dt = env.physics, env.physics.control_dt
    prev = env.world.rig.copy()
    for _ in range(60):
        obs, *_ = env.step(env.action_space.sample())
        rig = env.world.rig
        assert abs(rig.freq - prev.freq) <= p.motor_accel * dt + 1e-9 and 0 <= rig.freq <= p.freq_max
        assert np.all(np.abs(rig.xy - prev.xy) <= p.stage_speed_xy * dt + 1e-9)
        assert abs(rig.gap - prev.gap) <= p.stage_speed_z * dt + 1e-9
        assert np.all(np.abs(obs["observation"]) <= 1.0)
        prev = rig.copy()


def test_rgb_array_render():
    env = make_env("gather", n_particles=6, render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    env.step(np.ones(4))
    assert env.render().shape == frame.shape
    env.close()


def test_sandbox_yaml_builds_the_env():
    """configs/sandbox.yaml (the hand-testing knobs) stays in sync with PhysicsParams."""
    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / "sandbox.yaml").read_text(encoding="utf-8"))
    scene = cfg["scene"]
    phys = PhysicsParams(**cfg["physics"])
    assert phys == PhysicsParams(), "sandbox.yaml defaults drifted from PhysicsParams"
    env = make_env(scene["task"], physics=phys, n_particles=scene["n_particles"],
                   magnetization_angle=scene["magnetization_angle"])
    env.reset(seed=scene["seed"], options={"rig_gap": scene["rig_gap"], "rig_freq": scene["rig_freq"]})
    env.step(env.action_space.sample())
