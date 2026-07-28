# RoutePilot — Adaptive AI Task Router

RoutePilot is an experimental routing layer that learns which tool or model should handle each AI task while balancing **quality, cost, and latency**.

This repository is the rigorous contextual-bandit stage of a larger roadmap:

1. Synthetic, reproducible routing benchmark — **this version**
2. Real prompt dataset and real model/tool executors
3. FastAPI routing service and telemetry dashboard
4. Sequential, budget-aware reinforcement learning
5. Online adaptation, safety policies, and human escalation

## Why this version is stronger

The original proof of concept used one Q-learning run and three baselines. This upgrade adds:

- Multi-seed evaluation with 95% confidence intervals
- Q-learning, UCB1, and Thompson Sampling
- Random, always-cheapest, always-large, oracle-quality, and oracle-reward baselines
- Shared evaluation scenarios for fair comparisons
- Expected regret, latency, and cost-per-success metrics
- Configurable task/tool profiles in JSON
- Routing-stability analysis across seeds
- Reproducible CSV, JSON, and PNG outputs
- Unit tests and installable package structure
- Optional Gymnasium adapter for future DQN/PPO work

## Current environment

Tasks:

- extraction
- summarization
- code generation
- mathematics
- classification
- open question answering

Candidate tools:

- deterministic regex/script
- small LLM
- large LLM
- specialist API

The default reward is:

```text
reward = 2 × success − 0.5 × cost − 0.2 × latency
```

The probabilities are still synthetic. They are deliberately isolated in `configs/default.json` so they can be replaced later with measurements from real model executions.

## Run

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e .[dev]
python run_experiment.py
pytest
```

For the final 20-seed portfolio benchmark:

```bash
python run_experiment.py --config configs/rigorous.json
```

For the optional Gymnasium wrapper:

```bash
pip install -e .[rl,dev]
```

## Outputs

Running the experiment creates:

```text
results/
├── benchmark.png
├── learning_curves.png
├── per_seed_metrics.csv
├── routing_stability.csv
├── routing_stability.txt
├── run_config.json
├── summary.csv
└── summary.json
```

## Metrics

- Success rate
- Mean cost per task
- Mean latency per task
- Mean reward per task
- Cost per successful task
- Mean expected regret relative to the reward oracle
- Routing agreement across random seeds

## Repository structure

```text
routepilot/
├── configs/default.json
├── routepilot/
│   ├── config.py
│   ├── experiment.py
│   ├── gym_env.py
│   ├── policies.py
│   └── simulator.py
├── tests/
├── run_experiment.py
├── pyproject.toml
└── README.md
```

## Important interpretation

This stage is a **contextual-bandit benchmark**, not yet a sequential RL system. Each task is independent, so the action does not alter the next state.

The next major version will add a real benchmark dataset and execute actual tools/models. After real execution logs exist, the environment can add remaining budget, retries, deadlines, outages, and workflow progress to create a true sequential decision problem.

## Next milestone: real routing

The next implementation should add:

- A benchmark JSONL file with 300–500 real prompts
- Deterministic evaluators for extraction, math, JSON, code, and SQL
- Executor adapters for a script, small model, strong model, and specialist tool
- Real token cost and wall-clock latency
- Logged outcomes that replace the synthetic success matrix
- A shadow-mode API that recommends routes without affecting production

## Product direction

The long-term product is a vendor-neutral routing and observability layer for AI agents:

> Select the lowest-cost tool or model capable of completing each task within quality, safety, and latency constraints.
