# Upgrade notes from `rl-task-router`

## Preserve

Keep the original repository history. Add this version as the next commit rather than creating an unrelated repository.

## Suggested commit sequence

1. `refactor: package routing simulator and externalize configuration`
2. `feat: add UCB1 and Thompson Sampling baselines`
3. `feat: add multi-seed confidence intervals and regret metrics`
4. `test: add simulator and policy unit tests`
5. `docs: reposition project as RoutePilot contextual-bandit benchmark`

## Migration

The original files map as follows:

- `task_routing_env.py` → `routepilot/simulator.py` plus optional `routepilot/gym_env.py`
- `train.py` → `run_experiment.py` plus `routepilot/experiment.py`
- hardcoded arrays → `configs/default.json`
- `results.json` → richer per-seed and aggregate output files

## Do not add PPO yet

The current task is independent per step. PPO would add complexity without fixing the most important limitation: synthetic outcomes. Build the real task/executor/evaluator pipeline next, then add budget and workflow state before sequential RL.
