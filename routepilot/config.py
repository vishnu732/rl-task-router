"""Configuration models and validation for RoutePilot experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    success_value: float
    cost_weight: float
    latency_weight: float


@dataclass(frozen=True)
class EnvironmentConfig:
    task_types: tuple[str, ...]
    tools: tuple[str, ...]
    task_probabilities: np.ndarray
    success_probabilities: np.ndarray
    costs: np.ndarray
    latencies: np.ndarray
    reward: RewardConfig

    def expected_reward_matrix(self) -> np.ndarray:
        """Return E[reward | task, tool]."""
        return (
            self.reward.success_value * self.success_probabilities
            - self.reward.cost_weight * self.costs[None, :]
            - self.reward.latency_weight * self.latencies[None, :]
        )


@dataclass(frozen=True)
class ExperimentConfig:
    environment: EnvironmentConfig
    train_steps: int
    eval_steps: int
    seeds: int
    epsilon_start: float
    epsilon_end: float
    q_alpha: float
    ucb_exploration: float
    output_dir: str


def _as_float_array(value: Any, name: str, ndim: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array; got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment configuration from JSON."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    env_raw = raw["environment"]
    task_types = tuple(env_raw["task_types"])
    tools = tuple(env_raw["tools"])
    if len(task_types) == 0 or len(tools) == 0:
        raise ValueError("At least one task type and one tool are required")
    if len(set(task_types)) != len(task_types):
        raise ValueError("task_types must be unique")
    if len(set(tools)) != len(tools):
        raise ValueError("tools must be unique")

    task_probabilities = _as_float_array(
        env_raw["task_probabilities"], "task_probabilities", 1
    )
    success_probabilities = _as_float_array(
        env_raw["success_probabilities"], "success_probabilities", 2
    )
    costs = _as_float_array(env_raw["costs"], "costs", 1)
    latencies = _as_float_array(env_raw["latencies"], "latencies", 1)

    expected_shape = (len(task_types), len(tools))
    if success_probabilities.shape != expected_shape:
        raise ValueError(
            "success_probabilities must have shape "
            f"{expected_shape}; got {success_probabilities.shape}"
        )
    if task_probabilities.shape != (len(task_types),):
        raise ValueError("task_probabilities must match task_types")
    if costs.shape != (len(tools),) or latencies.shape != (len(tools),):
        raise ValueError("costs and latencies must match tools")
    if np.any(success_probabilities < 0) or np.any(success_probabilities > 1):
        raise ValueError("success_probabilities must be between 0 and 1")
    if np.any(task_probabilities < 0) or not np.isclose(task_probabilities.sum(), 1.0):
        raise ValueError("task_probabilities must be non-negative and sum to 1")
    if np.any(costs < 0) or np.any(latencies < 0):
        raise ValueError("costs and latencies must be non-negative")

    reward_raw = env_raw["reward"]
    reward = RewardConfig(
        success_value=float(reward_raw["success_value"]),
        cost_weight=float(reward_raw["cost_weight"]),
        latency_weight=float(reward_raw["latency_weight"]),
    )
    environment = EnvironmentConfig(
        task_types=task_types,
        tools=tools,
        task_probabilities=task_probabilities,
        success_probabilities=success_probabilities,
        costs=costs,
        latencies=latencies,
        reward=reward,
    )

    exp_raw = raw["experiment"]
    config = ExperimentConfig(
        environment=environment,
        train_steps=int(exp_raw["train_steps"]),
        eval_steps=int(exp_raw["eval_steps"]),
        seeds=int(exp_raw["seeds"]),
        epsilon_start=float(exp_raw["epsilon_start"]),
        epsilon_end=float(exp_raw["epsilon_end"]),
        q_alpha=float(exp_raw["q_alpha"]),
        ucb_exploration=float(exp_raw["ucb_exploration"]),
        output_dir=str(exp_raw.get("output_dir", "results")),
    )
    if config.train_steps <= 0 or config.eval_steps <= 0 or config.seeds <= 0:
        raise ValueError("train_steps, eval_steps and seeds must be positive")
    if not 0 <= config.epsilon_end <= config.epsilon_start <= 1:
        raise ValueError("Expected 0 <= epsilon_end <= epsilon_start <= 1")
    if not 0 < config.q_alpha <= 1:
        raise ValueError("q_alpha must be in (0, 1]")
    if config.ucb_exploration < 0:
        raise ValueError("ucb_exploration must be non-negative")
    return config
