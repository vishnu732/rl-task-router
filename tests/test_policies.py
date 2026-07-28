import numpy as np

from routepilot.config import load_config
from routepilot.policies import QLearningBandit, ThompsonSuccessPolicy, UCB1Policy


def test_q_learning_updates_selected_pair():
    policy = QLearningBandit(
        n_tasks=2,
        n_actions=3,
        seed=1,
        alpha=0.5,
        epsilon_start=0.0,
        epsilon_end=0.0,
    )
    policy.update(task=1, action=2, reward=1.0, success=True)
    assert np.isclose(policy.values[1, 2], 0.5)
    assert policy.counts[1, 2] == 1


def test_ucb_explores_every_action_for_a_context():
    policy = UCB1Policy(n_tasks=1, n_actions=4, seed=1, exploration=1.0)
    selected = []
    for _ in range(4):
        action = policy.select_action(0, training=True)
        selected.append(action)
        policy.update(0, action, reward=0.0, success=False)
    assert set(selected) == {0, 1, 2, 3}


def test_thompson_returns_valid_action():
    config = load_config("configs/default.json")
    policy = ThompsonSuccessPolicy(config.environment, seed=1)
    action = policy.select_action(task=0, training=True)
    assert 0 <= action < len(config.environment.tools)
