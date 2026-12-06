"""Tests del protocolo fijo de entrenamiento y evaluación de PPO-SB3."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ppo_sb3 import PROJECT_ROOT, ProtocolCallback, evaluate_deterministic, load_config


class OneStepEnv:
    def __init__(self) -> None:
        self.seeds: list[int] = []
        self.current_seed = 0

    def reset(self, *, seed: int):
        self.current_seed = seed
        self.seeds.append(seed)
        return np.array([seed], dtype=np.float32), {}

    def step(self, action):
        success = self.current_seed % 2 == 0
        reward = float(self.current_seed % 3)
        return np.zeros(1, dtype=np.float32), reward, success, not success, {"is_success": success}

    def close(self) -> None:
        pass


class DeterministicModel:
    def __init__(self) -> None:
        self.flags: list[bool] = []

    def predict(self, observation, deterministic=False):
        self.flags.append(deterministic)
        return np.zeros(1, dtype=np.float32), None


def test_default_config_matches_team_protocol():
    config = load_config(PROJECT_ROOT / "configs" / "ppo_sb3.yaml")
    assert config.algorithm == "ppo_sb3"
    assert config.seed == 0
    assert config.total_steps == 100_000
    assert (config.n_envs, config.n_steps, config.batch_size) == (16, 256, 1024)
    assert config.rollout_size == 4096
    assert config.net_arch == (256, 256)
    assert (config.eval_frequency, config.eval_episodes, config.eval_seed_start) == (5_000, 20, 10_000)
    assert config.output_path() == (
        PROJECT_ROOT / "stages" / "05_entrenamiento" / "output" / "curvas" / "ppo_sb3_s0.csv"
    )


def test_evaluation_is_deterministic_and_uses_fixed_seeds():
    env = OneStepEnv()
    model = DeterministicModel()
    success, mean_reward = evaluate_deterministic(
        model,
        episodes=4,
        seed_start=10_000,
        env_factory=lambda: env,
    )
    assert env.seeds == [10_000, 10_001, 10_002, 10_003]
    assert model.flags == [True, True, True, True]
    assert success == 50.0
    assert mean_reward == 1.0


def test_callback_streams_csv_and_evaluates_final_policy(tmp_path: Path):
    output = tmp_path / "curve.csv"
    callback = ProtocolCallback(
        total_steps=10_000,
        eval_frequency=5_000,
        eval_episodes=2,
        eval_seed_start=10_000,
        output_path=output,
        env_factory=OneStepEnv,
    )
    callback.model = DeterministicModel()
    callback._on_training_start()
    try:
        callback.num_timesteps = 5_008
        assert callback._on_step()
        callback.num_timesteps = 10_000
        assert callback._on_step()
        callback.num_timesteps = 12_288
        callback._on_training_end()
    finally:
        callback.close()

    with output.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.reader(csv_file))
    assert rows[0] == ["pasos", "exito", "recompensa_media"]
    assert [int(row[0]) for row in rows[1:]] == [5_000, 12_288]
    assert [float(row[1]) for row in rows[1:]] == [50.0, 50.0]
