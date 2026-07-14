"""A Gymnasium environment for *learned task routing* in agentic pipelines.

Motivation: agentic workflow engines (see AgenticWorkflow_AutomationEngine)
decompose a request into tasks and route each task to a tool or model. That
routing is usually hardcoded. Here, routing is learned: each incoming task
has a type, each tool has a different success profile, cost, and latency,
and a policy must learn which tool to call for which task to maximise
success while keeping cost and latency down.

Formally this is a contextual bandit (tasks arrive i.i.d., so the action
does not change the next state); it is wrapped as a Gymnasium environment
so that any RL algorithm — tabular Q-learning here, DQN/PPO later — can be
plugged in unchanged.

    obs     : Discrete(6)  — the type of the task that just arrived
    action  : Discrete(4)  — which tool to route it to
    reward  : 2 * success − w_c * cost − w_l * latency
    episode : `horizon` consecutive tasks (default 64)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

TASK_TYPES = [
    "extraction",       # pull structured fields out of text
    "summarization",    # condense a document
    "code_gen",         # write or fix code
    "math",             # numeric / symbolic reasoning
    "classification",   # label an input
    "open_qa",          # open-ended question answering
]

TOOLS = [
    "regex_script",     # cheap deterministic script
    "small_llm",        # fast, cheap, mediocre
    "large_llm",        # strong generalist, expensive, slow
    "specialist_api",   # domain expert: great at code/math, poor elsewhere
]

# SUCCESS[task_type, tool] = probability the tool completes the task.
# Rows: task types (order above). Cols: tools (order above).
SUCCESS = np.array([
    # regex  small  large  specialist
    [0.95,  0.60,  0.85,  0.40],   # extraction
    [0.05,  0.70,  0.90,  0.30],   # summarization
    [0.02,  0.45,  0.85,  0.92],   # code_gen
    [0.10,  0.35,  0.75,  0.95],   # math
    [0.80,  0.75,  0.88,  0.50],   # classification
    [0.01,  0.65,  0.92,  0.35],   # open_qa
])

COST = np.array([0.02, 0.10, 1.00, 0.45])       # normalised $ per call
LATENCY = np.array([0.05, 0.30, 1.00, 0.60])    # normalised seconds per call


class TaskRoutingEnv(gym.Env):
    """Route each arriving task to one of several tools."""

    metadata = {"render_modes": []}

    def __init__(self, horizon: int = 64, cost_weight: float = 0.5,
                 latency_weight: float = 0.2):
        super().__init__()
        self.horizon = horizon
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.observation_space = spaces.Discrete(len(TASK_TYPES))
        self.action_space = spaces.Discrete(len(TOOLS))
        self._t = 0
        self._task = 0

    def _sample_task(self) -> int:
        return int(self.np_random.integers(len(TASK_TYPES)))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._task = self._sample_task()
        return self._task, {}

    def step(self, action: int):
        assert self.action_space.contains(action)
        success = bool(self.np_random.random() < SUCCESS[self._task, action])
        reward = (2.0 * success
                  - self.cost_weight * COST[action]
                  - self.latency_weight * LATENCY[action])
        info = {
            "task_type": TASK_TYPES[self._task],
            "tool": TOOLS[action],
            "success": success,
            "cost": float(COST[action]),
            "latency": float(LATENCY[action]),
        }
        self._t += 1
        truncated = self._t >= self.horizon
        self._task = self._sample_task()
        return self._task, float(reward), False, truncated, info


def expected_reward_matrix(env: TaskRoutingEnv) -> np.ndarray:
    """E[reward | task, tool] — used for the oracle baseline."""
    return (2.0 * SUCCESS
            - env.cost_weight * COST[None, :]
            - env.latency_weight * LATENCY[None, :])
