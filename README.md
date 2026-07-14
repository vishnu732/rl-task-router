# RL Task Router

**Can a small RL policy learn *which tool to call* better than "just use the
biggest model"?** Yes — in this benchmark it matches an oracle router and
beats the always-largest-LLM baseline on success rate at **~66% lower cost**.

A custom [Gymnasium](https://gymnasium.farama.org/) environment simulating
task routing in an agentic pipeline, plus a tabular Q-learning router and
baselines. Motivated by my
[AgenticWorkflow_AutomationEngine](https://github.com/vishnu732/AgenticWorkflow_AutomationEngine)
project, where task→tool routing is hardcoded; here, routing is *learned*.

## The environment

Each step, a task arrives (`extraction`, `summarization`, `code_gen`,
`math`, `classification`, `open_qa`) and the agent routes it to one of four
tools with very different profiles:

| Tool | Good at | Cost | Latency |
|---|---|---|---|
| `regex_script` | extraction, classification | 0.02 | 0.05 |
| `small_llm` | broad but mediocre | 0.10 | 0.30 |
| `large_llm` | strong generalist | 1.00 | 1.00 |
| `specialist_api` | code, math | 0.45 | 0.60 |

`reward = 2·success − 0.5·cost − 0.2·latency`. Tasks arrive i.i.d., so this
is a **contextual bandit** — implemented as a Gymnasium env so any RL
algorithm (DQN, PPO) can be dropped in unchanged.

## Results

400 training episodes, then 200 held-out evaluation episodes
(12,800 tasks) per policy, seed 0:

| Policy | Success rate | Cost / task | Reward / task |
|---|---|---|---|
| random | 58.2% | 0.393 | 0.870 |
| always_large (biggest model every time) | 85.4% | 1.000 | 1.007 |
| **Q-learning router** | **87.2%** | **0.341** | **1.486** |
| oracle (per-type expected-reward argmax) | 82.5% | 0.190 | 1.491 |

![Learning curve](results/learning_curve.png)

- The learned router recovers the oracle's routing on **5 of 6 task types**
  (`results/policy.txt`) and reaches oracle-level reward (within 0.4%).
- It *out-succeeds* the oracle because the oracle maximises reward (which
  trades some success away for cost); the router found a near-tie route for
  `open_qa` that pays a bit more for more successes.
- The interesting economics: vs. always-largest-model, the router is
  **+1.8pp success at roughly a third of the cost**.

## Reproduce

```bash
pip install -r requirements.txt
python train.py --episodes 400 --seed 0
```

## Files

```
task_routing_env.py   # Gymnasium env: tasks, tools, success/cost/latency model
train.py              # Q-learning + random/always-large/oracle baselines, plots
results/              # results.json, policy.txt, learning_curve.png
```

## Limitations & next steps

- Success probabilities are synthetic; the natural next step is estimating
  them from real tool-call logs (e.g. from my agentic workflow engine).
- Tasks are i.i.d. — no queueing or budget dynamics yet. Adding a per-episode
  cost *budget* makes it a true sequential RL problem (state = remaining
  budget), where DQN/PPO should beat the bandit solution.
- Safety extension: add a high-risk task type where wrong answers are
  penalised heavily — the router should learn to escalate those to the
  most reliable tool, a small model of *risk-sensitive routing*.
