"""API tests of ``MagSwarmEnv``: Gymnasium's check_env, spaces, determinism, HER reward."""

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from magswarm import GatherTask, MagSwarmEnv, PhysicsParams, ReachTask
from magswarm.env import make_env


@pytest.mark.parametrize("obs_mode", ["vector", "image"])
@pytest.mark.parametrize("task", ["reach", "gather"])
def test_check_env(obs_mode, task):
    env = make_env(task, obs_mode=obs_mode, n_particles=4, n_max=6, max_steps=20)
    check_env(env, skip_render_check=True)
    env.close()


def test_spaces_and_shapes():
    env = make_env("gather", physics=PhysicsParams(particle_kind="soft"), n_particles=5, n_max=8)
    obs, info = env.reset(seed=0)
    assert env.action_space.shape == (8,)
    assert obs["observation"].shape == (8 + 16 + 8,)
    assert obs["observation"][8 + 16:][:5].tolist() == [1.0] * 5  # mask
    assert obs["observation"][8 + 16:][5:].tolist() == [0.0] * 3
    assert obs["desired_goal"].shape == (3,) and obs["achieved_goal"].shape == (3,)
    assert "is_success" in info and "fraction_inside" in info
    img_env = make_env("gather", obs_mode="image", n_particles=5, image_size=32)
    img, _ = img_env.reset(seed=0)
    assert img.shape == (4, 32, 32) and img.dtype == np.uint8
    assert img[0].max() == 255 and img[1].max() > 0
    img_env.step(np.array([0, 0, 0, 1, 0, 0, 0, 1.0]))  # magnets on: field channels light up
    img = img_env._get_obs()
    assert img[2].max() > 128 and img[3].max() > 0


def test_determinism():
    def rollout(seed):
        env = make_env("gather", n_particles=6, max_steps=30)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        out = [obs["observation"]]
        for _ in range(30):
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 8))
            out.append(obs["observation"])
            if term or trunc:
                break
        return np.stack(out)

    a, b, c = rollout(7), rollout(7), rollout(8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a[: len(c)], c[: len(a)])


def test_her_compute_reward_matches_step_reward():
    env = make_env("reach", max_steps=10)
    obs, _ = env.reset(seed=1)
    achieved, desired, rewards, infos = [], [], [], []
    for _ in range(10):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        achieved.append(obs["achieved_goal"]); desired.append(obs["desired_goal"])
        rewards.append(r); infos.append(info)
        if term or trunc:
            break
    batch = env.compute_reward(np.stack(achieved), np.stack(desired), infos)
    assert batch.shape == (len(rewards),)
    assert np.allclose(batch, np.array(rewards), atol=1e-5)
    # scalar form
    assert np.isclose(env.compute_reward(achieved[0], desired[0], infos[0]), rewards[0], atol=1e-5)


def test_reset_options_override_goal_and_physics():
    env = make_env("reach")
    obs, _ = env.reset(seed=0, options={"goal": [1.0, 2.0], "physics": {"b_sat": 9.0},
                                        "particle_pos": [[4.0, 4.0]], "source_dir": [[2.0, 0, 0], [0, 0, -1.0]]})
    assert np.allclose(obs["desired_goal"], [1.0, 2.0])
    assert env.physics.b_sat == 9.0 and env.base_physics.b_sat != 9.0
    assert np.allclose(env.state.particle_pos[0], [4.0, 4.0])
    assert np.allclose(env.state.source_dir, [[1, 0, 0], [0, 0, -1]])


def test_domain_randomization_samples_each_reset():
    phys = PhysicsParams(randomize={"particle_radius": (0.05, 0.1)})
    env = MagSwarmEnv(task=ReachTask(phys), physics=phys, n_particles=1)
    env.reset(seed=0); a = env.physics.particle_radius
    env.reset(seed=1); b = env.physics.particle_radius
    assert a != b and 0.05 <= a <= 0.1


def test_success_terminates_reach():
    env = make_env("reach", max_steps=50)
    env.reset(seed=0, options={"goal": [4.0, 4.0], "particle_pos": [[4.05, 4.0]]})
    _, r, term, trunc, info = env.step(np.zeros(8))
    assert info["is_success"] and term and r > 0


def test_rgb_array_render():
    env = make_env("gather", n_particles=8, render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    env.step(np.ones(8))
    frame2 = env.render()
    assert frame2.shape == frame.shape
    env.close()


def test_permanent_particles_env():
    phys = PhysicsParams(particle_kind="permanent")
    env = make_env("gather", physics=phys, n_particles=4, n_max=6, max_steps=20)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs["observation"].shape == (8 + 12 + 6 + 18,)
    dirs = obs["observation"][-18:].reshape(6, 3)
    assert np.allclose(np.linalg.norm(dirs[:4], axis=1), 1.0, atol=1e-6) and np.all(dirs[4:] == 0)
    assert np.allclose(dirs[:4, 2], 0.0, atol=1e-6)  # robots start lying flat


def test_magnets_stay_put():
    env = make_env("gather", n_particles=4)
    env.reset(seed=0)
    pos0 = env.state.source_pos.copy()
    for _ in range(20):
        env.step(env.action_space.sample())
    assert np.array_equal(env.state.source_pos, pos0)


def test_sandbox_yaml_builds_the_env():
    """configs/sandbox.yaml (the hand-testing knobs) stays in sync with PhysicsParams."""
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / "sandbox.yaml").read_text())
    scene = cfg["scene"]
    phys = PhysicsParams(**cfg["physics"])
    assert phys == PhysicsParams(), "sandbox.yaml defaults drifted from PhysicsParams"
    env = make_env(scene["task"], physics=phys, n_particles=scene["n_particles"])
    env.reset(seed=scene["seed"], options={"particle_size": np.ones(scene["n_particles"]),
                                           "source_dir": scene["source_dir"], "source_u": scene["source_u"]})
    env.step(env.action_space.sample())
