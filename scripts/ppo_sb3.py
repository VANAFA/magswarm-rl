"""Entrena el PPO de Stable-Baselines3 con el protocolo común del equipo.

Uso desde la raíz del repositorio::

    python scripts/ppo_sb3.py --seed 0

La configuración por defecto usa ``make_env("reach")`` con objetivos normalizados,
100.000 pasos nominales y evaluaciones deterministas sobre las semillas
10.000 a 10.019 cada 5.000 pasos.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch.nn as nn
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from magswarm.env import make_env


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "ppo_sb3.yaml"


def make_ppo_env():
    """Normaliza los objetivos sin modificar la fisica ni la recompensa."""
    env = make_env("reach")
    original = env.observation_space.spaces
    normalized = dict(original)

    keys = ("achieved_goal", "desired_goal")

    for key in keys:
        normalized[key] = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=original[key].shape,
            dtype=np.float32,
        )

    def normalize(obs):
        result = dict(obs)
        for key in keys:
            low = original[key].low
            high = original[key].high
            result[key] = (
                2.0 * (obs[key] - low) / (high - low) - 1.0
            ).astype(np.float32)
        return result

    return gym.wrappers.TransformObservation(
        env,
        normalize,
        spaces.Dict(normalized),
    )


class PredictsActions(Protocol):
    def predict(self, observation: Any, deterministic: bool = False) -> tuple[Any, Any]: ...


@dataclass(frozen=True)
class TrainingConfig:
    algorithm: str
    seed: int
    total_steps: int
    n_envs: int
    n_steps: int
    batch_size: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    net_arch: tuple[int, ...]
    device: str
    eval_frequency: int
    eval_episodes: int
    eval_seed_start: int
    output: str

    @property
    def rollout_size(self) -> int:
        return self.n_envs * self.n_steps

    def output_path(self) -> Path:
        path = Path(self.output.format(seed=self.seed))
        return path if path.is_absolute() else PROJECT_ROOT / path


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def load_config(path: Path) -> TrainingConfig:
    """Carga y valida el YAML de un experimento de PPO."""
    raw = _require_mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    training = _require_mapping(raw.get("training"), "training")
    evaluation = _require_mapping(raw.get("evaluation"), "evaluation")
    config = TrainingConfig(
        algorithm=str(raw.get("algorithm", "")),
        seed=int(raw.get("seed", 0)),
        total_steps=int(training["total_steps"]),
        n_envs=int(training["n_envs"]),
        n_steps=int(training["n_steps"]),
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        gamma=float(training["gamma"]),
        gae_lambda=float(training["gae_lambda"]),
        clip_range=float(training["clip_range"]),
        ent_coef=float(training["ent_coef"]),
        net_arch=tuple(int(width) for width in training["net_arch"]),
        device=str(training.get("device", "auto")),
        eval_frequency=int(evaluation["frequency"]),
        eval_episodes=int(evaluation["episodes"]),
        eval_seed_start=int(evaluation["seed_start"]),
        output=str(raw["output"]),
    )
    validate_config(config)
    return config


def validate_config(config: TrainingConfig) -> None:
    """Evita configuraciones que rompan silenciosamente el protocolo común."""
    if config.algorithm != "ppo_sb3":
        raise ValueError("algorithm must be 'ppo_sb3'")
    for name in ("total_steps", "n_envs", "n_steps", "batch_size", "eval_frequency", "eval_episodes"):
        if getattr(config, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if config.seed < 0 or config.eval_seed_start < 0:
        raise ValueError("seeds must be non-negative")
    if config.total_steps % config.n_envs:
        raise ValueError("total_steps must be divisible by n_envs")
    if config.total_steps % config.eval_frequency:
        raise ValueError("eval_frequency must divide total_steps")
    if config.batch_size > config.rollout_size or config.rollout_size % config.batch_size:
        raise ValueError("batch_size must divide n_envs * n_steps")
    if config.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if not config.net_arch or any(width <= 0 for width in config.net_arch):
        raise ValueError("net_arch must contain positive layer widths")
    if not 0.0 < config.gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if not 0.0 <= config.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1]")
    if not 0.0 < config.clip_range < 1.0:
        raise ValueError("clip_range must be in (0, 1)")


def evaluate_deterministic(
    model: PredictsActions,
    episodes: int,
    seed_start: int,
    env_factory: Callable[[], Any] = make_ppo_env,
) -> tuple[float, float]:
    """Devuelve porcentaje de éxito y retorno no descontado medio."""
    returns: list[float] = []
    successes: list[bool] = []
    env = env_factory()
    try:
        for seed in range(seed_start, seed_start + episodes):
            observation, _ = env.reset(seed=seed)
            episode_return = 0.0
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                if terminated or truncated:
                    returns.append(episode_return)
                    successes.append(bool(info.get("is_success", False)))
                    break
    finally:
        env.close()
    return 100.0 * float(np.mean(successes)), float(np.mean(returns))


class ProtocolCallback(BaseCallback):
    """Evalúa y escribe el CSV incrementalmente hasta completar el ultimo rollout."""

    def __init__(
        self,
        *,
        total_steps: int,
        eval_frequency: int,
        eval_episodes: int,
        eval_seed_start: int,
        output_path: Path,
        env_factory: Callable[[], Any] = make_ppo_env,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.total_steps = total_steps
        self.eval_frequency = eval_frequency
        self.eval_episodes = eval_episodes
        self.eval_seed_start = eval_seed_start
        self.output_path = output_path
        self.env_factory = env_factory
        self.next_evaluation = eval_frequency
        self._csv_file: Any = None
        self._writer: csv.writer | None = None

    def _on_training_start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_file = self.output_path.open("x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow(["pasos", "exito", "recompensa_media"])
        self._csv_file.flush()

    def _record_evaluation(self, steps: int) -> None:
        success, mean_reward = evaluate_deterministic(
            self.model,
            episodes=self.eval_episodes,
            seed_start=self.eval_seed_start,
            env_factory=self.env_factory,
        )
        assert self._writer is not None and self._csv_file is not None
        self._writer.writerow(
            [steps, f"{success:.1f}", f"{mean_reward:.6f}"]
        )
        self._csv_file.flush()

        if self.verbose:
            print(
                f"eval pasos={steps} "
                f"exito={success:.1f}% recompensa_media={mean_reward:.3f}",
                flush=True,
            )

    def _on_step(self) -> bool:
        # Las evaluaciones intermedias usan la politica disponible
        # en la frontera nominal del presupuesto.
        while (
            self.next_evaluation <= self.num_timesteps
            and self.next_evaluation < self.total_steps
        ):
            self._record_evaluation(self.next_evaluation)
            self.next_evaluation += self.eval_frequency

        # No interrumpir un rollout antes de actualizar la politica.
        return True

    def _on_training_end(self) -> None:
        # Evaluar despues de la ultima actualizacion de PPO.
        self._record_evaluation(self.num_timesteps)
        self.close()

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._writer = None


def build_model(config: TrainingConfig) -> tuple[PPO, DummyVecEnv]:
    """Crea los entornos Reach con objetivos normalizados y el PPO de SB3."""
    train_env = make_vec_env(
        make_ppo_env,
        n_envs=config.n_envs,
        seed=config.seed,
        vec_env_cls=DummyVecEnv,
    )
    model = PPO(
        "MultiInputPolicy",
        train_env,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        policy_kwargs={"net_arch": list(config.net_arch), "activation_fn": nn.ReLU},
        seed=config.seed,
        device=config.device,
        verbose=1,
    )
    return model, train_env


def validate_output(config: TrainingConfig) -> None:
    """Reserva la carpeta de curvas para el protocolo oficial."""
    reference = load_config(DEFAULT_CONFIG)
    official_dir = reference.output_path().resolve().parent
    output_path = config.output_path().resolve()

    if not output_path.is_relative_to(official_dir):
        return

    expected = replace(
        reference,
        seed=config.seed,
        device=config.device,
    )

    if (
        config.seed not in range(5)
        or config != replace(expected, output=config.output)
        or output_path != expected.output_path().resolve()
    ):
        raise ValueError(
            "Corrida no oficial: indicar --output con una ruta "
            "fuera de la carpeta de curvas oficiales."
        )


def run_training(config: TrainingConfig) -> Path:
    validate_output(config)
    output_path = config.output_path()
    model_path = PROJECT_ROOT / "runs" / f"{output_path.stem}.zip"

    for path in (output_path, model_path):
        if path.exists():
            raise FileExistsError(f"El archivo ya existe: {path}")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    callback = ProtocolCallback(
        total_steps=config.total_steps,
        eval_frequency=config.eval_frequency,
        eval_episodes=config.eval_episodes,
        eval_seed_start=config.eval_seed_start,
        output_path=output_path,
        verbose=1,
    )
    model, train_env = build_model(config)
    try:
        # SB3 completa el ultimo rollout antes de terminar.
        model.learn(total_timesteps=config.total_steps, callback=callback)
        model.save(str(model_path))
        print(f"Modelo guardado en {model_path}", flush=True)
    finally:
        callback.close()
        train_env.close()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", "--semilla", dest="seed", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--eval-frequency", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output")
    return parser.parse_args()


def apply_overrides(config: TrainingConfig, args: argparse.Namespace) -> TrainingConfig:
    updates = {
        field: value
        for field, value in {
            "seed": args.seed,
            "total_steps": args.total_steps,
            "eval_frequency": args.eval_frequency,
            "eval_episodes": args.eval_episodes,
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "device": args.device,
            "output": args.output,
        }.items()
        if value is not None
    }
    result = replace(config, **updates)
    validate_config(result)
    return result


def main() -> None:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = apply_overrides(load_config(config_path), args)
    output = run_training(config)
    print(f"CSV guardado en {output}", flush=True)


if __name__ == "__main__":
    main()
