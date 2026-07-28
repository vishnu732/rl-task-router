"""A deterministic-stream simulator for task-routing experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import EnvironmentConfig


@dataclass(frozen=True)
class Scenario:
    """A shared stream used to compare policies under identical conditions."""

    tasks: np.ndarray
    success_uniforms: np.ndarray

    @property
    def steps(self) -> int:
        return int(self.tasks.shape[0])


@dataclass(frozen=True)
class StepOutcome:
    task: int
    action: int
    success: bool
    reward: float
    cost: float
    latency: float
    expected_reward: float
    oracle_expected_reward: float


class TaskRoutingSimulator:
    """Simulate task-to-tool routing with shared random-number streams."""

    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.expected_rewards = config.expected_reward_matrix()
        self.oracle_actions = np.argmax(self.expected_rewards, axis=1)

    @property
    def n_tasks(self) -> int:
        return len(self.config.task_types)

    @property
    def n_actions(self) -> int:
        return len(self.config.tools)

    def generate_scenario(self, steps: int, seed: int) -> Scenario:
        if steps <= 0:
            raise ValueError("steps must be positive")
        rng = np.random.default_rng(seed)
        tasks = rng.choice(
            self.n_tasks,
            size=steps,
            p=self.config.task_probabilities,
        ).astype(int)
        success_uniforms = rng.random(steps)
        return Scenario(tasks=tasks, success_uniforms=success_uniforms)

    def resolve(self, task: int, action: int, success_uniform: float) -> StepOutcome:
        if not 0 <= task < self.n_tasks:
            raise IndexError(f"Unknown task index: {task}")
        if not 0 <= action < self.n_actions:
            raise IndexError(f"Unknown action index: {action}")
        success = bool(
            success_uniform < self.config.success_probabilities[task, action]
        )
        reward = (
            self.config.reward.success_value * float(success)
            - self.config.reward.cost_weight * self.config.costs[action]
            - self.config.reward.latency_weight * self.config.latencies[action]
        )
        return StepOutcome(
            task=task,
            action=action,
            success=success,
            reward=float(reward),
            cost=float(self.config.costs[action]),
            latency=float(self.config.latencies[action]),
            expected_reward=float(self.expected_rewards[task, action]),
            oracle_expected_reward=float(
                self.expected_rewards[task, self.oracle_actions[task]]
            ),
        )
