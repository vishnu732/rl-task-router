from pathlib import Path

from routepilot.config import load_config


def test_default_config_loads():
    config = load_config(Path("configs/default.json"))
    assert len(config.environment.task_types) == 6
    assert len(config.environment.tools) == 4
    assert config.environment.success_probabilities.shape == (6, 4)
    assert config.seeds == 10
