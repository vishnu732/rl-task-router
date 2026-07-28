import numpy as np

from routepilot.config import load_config
from routepilot.simulator import TaskRoutingSimulator


def test_scenarios_are_reproducible():
    simulator = TaskRoutingSimulator(load_config("configs/default.json").environment)
    first = simulator.generate_scenario(100, seed=42)
    second = simulator.generate_scenario(100, seed=42)
    assert np.array_equal(first.tasks, second.tasks)
    assert np.array_equal(first.success_uniforms, second.success_uniforms)


def test_reward_matches_formula():
    config = load_config("configs/default.json")
    simulator = TaskRoutingSimulator(config.environment)
    outcome = simulator.resolve(task=0, action=0, success_uniform=0.0)
    expected = 2.0 - 0.5 * 0.02 - 0.2 * 0.05
    assert outcome.success is True
    assert np.isclose(outcome.reward, expected)
    assert outcome.oracle_expected_reward >= outcome.expected_reward
