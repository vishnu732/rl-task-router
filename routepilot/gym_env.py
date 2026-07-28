"""Optional Gymnasium adapter for future DQN/PPO experiments."""

from __future__ import annotations

import numpy as np

from .config import EnvironmentConfig

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - exercised only without optional dep
    gym = None
    spaces = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


if gym is not None:

    class GymTaskRoutingEnv(gym.Env):
        """Gymnasium wrapper around the synthetic contextual-bandit setup."""

        metadata = {"render_modes": []}

        def __init__(self, config: EnvironmentConfig, horizon: int = 64):
            super().__init__()
            if horizon <= 0:
                raise ValueError("horizon must be positive")
            self.config = config
            self.horizon = horizon
            self.observation_space = spaces.Discrete(len(config.task_types))
            self.action_space = spaces.Discrete(len(config.tools))
            self._step = 0
            self._task = 0

        def _sample_task(self) -> int:
            return int(
                self.np_random.choice(
                    len(self.config.task_types), p=self.config.task_probabilities
                )
            )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._step = 0
            self._task = self._sample_task()
            return self._task, {}

        def step(self, action: int):
            if not self.action_space.contains(action):
                raise ValueError(f"Invalid action: {action}")
            success = bool(
                self.np_random.random()
                < self.config.success_probabilities[self._task, action]
            )
            reward = (
                self.config.reward.success_value * float(success)
                - self.config.reward.cost_weight * self.config.costs[action]
                - self.config.reward.latency_weight * self.config.latencies[action]
            )
            info = {
                "task_type": self.config.task_types[self._task],
                "tool": self.config.tools[action],
                "success": success,
                "cost": float(self.config.costs[action]),
                "latency": float(self.config.latencies[action]),
            }
            self._step += 1
            truncated = self._step >= self.horizon
            self._task = self._sample_task()
            return self._task, float(reward), False, truncated, info

else:

    class GymTaskRoutingEnv:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Gymnasium is not installed. Install the optional RL dependencies "
                "with `pip install -e .[rl]`."
            ) from _IMPORT_ERROR
