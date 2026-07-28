"""Routing policies and contextual-bandit learners."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import EnvironmentConfig


class Policy(ABC):
    """Common interface for trainable and static routing policies."""

    name: str

    @abstractmethod
    def select_action(self, task: int, training: bool = False) -> int:
        raise NotImplementedError

    def update(self, task: int, action: int, reward: float, success: bool) -> None:
        """Consume one observed outcome. Static policies ignore it."""

    def set_progress(self, progress: float) -> None:
        """Set normalized training progress in [0, 1]."""

    def routing_table(self) -> np.ndarray | None:
        return None


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, n_actions: int, seed: int):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def select_action(self, task: int, training: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))


class FixedActionPolicy(Policy):
    def __init__(self, name: str, action: int):
        self.name = name
        self.action = int(action)

    def select_action(self, task: int, training: bool = False) -> int:
        return self.action


class PerTaskStaticPolicy(Policy):
    def __init__(self, name: str, actions: np.ndarray):
        self.name = name
        self.actions = np.asarray(actions, dtype=int)

    def select_action(self, task: int, training: bool = False) -> int:
        return int(self.actions[task])

    def routing_table(self) -> np.ndarray:
        return self.actions.copy()


class QLearningBandit(Policy):
    """Constant-step-size contextual-bandit value learner."""

    name = "q_learning"

    def __init__(
        self,
        n_tasks: int,
        n_actions: int,
        seed: int,
        alpha: float,
        epsilon_start: float,
        epsilon_end: float,
    ):
        self.values = np.zeros((n_tasks, n_actions), dtype=float)
        self.counts = np.zeros((n_tasks, n_actions), dtype=int)
        self.alpha = alpha
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon = epsilon_start
        self.rng = np.random.default_rng(seed)

    def set_progress(self, progress: float) -> None:
        clipped = min(max(progress, 0.0), 1.0)
        self.epsilon = self.epsilon_start + (
            self.epsilon_end - self.epsilon_start
        ) * clipped

    def select_action(self, task: int, training: bool = False) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.values.shape[1]))
        return _random_argmax(self.values[task], self.rng)

    def update(self, task: int, action: int, reward: float, success: bool) -> None:
        self.counts[task, action] += 1
        self.values[task, action] += self.alpha * (
            reward - self.values[task, action]
        )

    def routing_table(self) -> np.ndarray:
        return np.argmax(self.values, axis=1)


class UCB1Policy(Policy):
    """Per-task UCB1 learner over observed scalar rewards."""

    name = "ucb1"

    def __init__(self, n_tasks: int, n_actions: int, seed: int, exploration: float):
        self.reward_sums = np.zeros((n_tasks, n_actions), dtype=float)
        self.counts = np.zeros((n_tasks, n_actions), dtype=int)
        self.context_counts = np.zeros(n_tasks, dtype=int)
        self.exploration = exploration
        self.rng = np.random.default_rng(seed)

    def select_action(self, task: int, training: bool = False) -> int:
        if not training:
            means = np.divide(
                self.reward_sums[task],
                self.counts[task],
                out=np.full_like(self.reward_sums[task], -np.inf),
                where=self.counts[task] > 0,
            )
            return _random_argmax(means, self.rng)

        untried = np.flatnonzero(self.counts[task] == 0)
        if untried.size:
            return int(self.rng.choice(untried))
        means = self.reward_sums[task] / self.counts[task]
        bonus = self.exploration * np.sqrt(
            np.log(max(self.context_counts[task], 1)) / self.counts[task]
        )
        return _random_argmax(means + bonus, self.rng)

    def update(self, task: int, action: int, reward: float, success: bool) -> None:
        self.context_counts[task] += 1
        self.counts[task, action] += 1
        self.reward_sums[task, action] += reward

    def routing_table(self) -> np.ndarray:
        means = np.divide(
            self.reward_sums,
            self.counts,
            out=np.full_like(self.reward_sums, -np.inf),
            where=self.counts > 0,
        )
        return np.argmax(means, axis=1)


class ThompsonSuccessPolicy(Policy):
    """Thompson sampling over success probabilities with known costs/latencies."""

    name = "thompson_sampling"

    def __init__(self, config: EnvironmentConfig, seed: int):
        shape = config.success_probabilities.shape
        self.alpha = np.ones(shape, dtype=float)
        self.beta = np.ones(shape, dtype=float)
        self.config = config
        self.rng = np.random.default_rng(seed)

    def select_action(self, task: int, training: bool = False) -> int:
        if training:
            sampled_success = self.rng.beta(self.alpha[task], self.beta[task])
        else:
            sampled_success = self.alpha[task] / (
                self.alpha[task] + self.beta[task]
            )
        expected_rewards = (
            self.config.reward.success_value * sampled_success
            - self.config.reward.cost_weight * self.config.costs
            - self.config.reward.latency_weight * self.config.latencies
        )
        return _random_argmax(expected_rewards, self.rng)

    def update(self, task: int, action: int, reward: float, success: bool) -> None:
        self.alpha[task, action] += int(success)
        self.beta[task, action] += int(not success)

    def routing_table(self) -> np.ndarray:
        means = self.alpha / (self.alpha + self.beta)
        expected_rewards = (
            self.config.reward.success_value * means
            - self.config.reward.cost_weight * self.config.costs[None, :]
            - self.config.reward.latency_weight * self.config.latencies[None, :]
        )
        return np.argmax(expected_rewards, axis=1)


def _random_argmax(values: np.ndarray, rng: np.random.Generator) -> int:
    """Argmax with random tie-breaking to avoid systematic first-action bias."""
    max_value = np.max(values)
    candidates = np.flatnonzero(np.isclose(values, max_value))
    return int(rng.choice(candidates))
