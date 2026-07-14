"""Train a tabular Q-learning router and benchmark it against baselines.

Baselines:
    random        pick any tool uniformly
    always_large  always call the biggest model (the "just use GPT-∞" policy)
    oracle        per-task-type argmax of *expected* reward (upper bound)

Outputs:
    results/results.json         success rate, cost, reward for every policy
    results/learning_curve.png   Q-learning episode return vs. baselines
    results/policy.txt           the learned task-type -> tool routing table

Usage:
    python train.py --episodes 400 --seed 0
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task_routing_env import (TaskRoutingEnv, TASK_TYPES, TOOLS,
                              expected_reward_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def train_q_learning(env, episodes, seed, alpha=0.15, eps_start=1.0,
                     eps_end=0.05):
    """Tabular Q-learning. Tasks are i.i.d. (contextual bandit), so the
    bootstrap term is dropped (gamma = 0) and the update is a running
    average of observed rewards per (task, tool)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    returns = []
    for ep in range(episodes):
        eps = eps_start + (eps_end - eps_start) * ep / max(episodes - 1, 1)
        obs, _ = env.reset(seed=seed * 10_000 + ep)
        done, ep_ret = False, 0.0
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(env.action_space.n))
            else:
                a = int(np.argmax(Q[obs]))
            nxt, r, term, trunc, _ = env.step(a)
            Q[obs, a] += alpha * (r - Q[obs, a])
            ep_ret += r
            obs, done = nxt, (term or trunc)
        returns.append(ep_ret / env.horizon)  # mean reward per task
    return Q, np.array(returns)


def evaluate(env, policy_fn, episodes, seed):
    succ, cost, rew, n = 0, 0.0, 0.0, 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(obs))
            succ += info["success"]; cost += info["cost"]; rew += r; n += 1
            done = term or trunc
    return {"success_rate": succ / n, "mean_cost_per_task": cost / n,
            "mean_reward_per_task": rew / n, "tasks": n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    env = TaskRoutingEnv()
    Q, curve = train_q_learning(env, args.episodes, args.seed)
    ER = expected_reward_matrix(env)
    rng = np.random.default_rng(args.seed + 1)

    policies = {
        "random": lambda s: int(rng.integers(len(TOOLS))),
        "always_large": lambda s: TOOLS.index("large_llm"),
        "q_learning": lambda s: int(np.argmax(Q[s])),
        "oracle": lambda s: int(np.argmax(ER[s])),
    }
    results = {name: evaluate(env, fn, args.eval_episodes, seed=90_000)
               for name, fn in policies.items()}

    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Learned routing table (and whether it matches the oracle).
    lines = ["task_type       -> learned tool     (oracle tool)"]
    for t, name in enumerate(TASK_TYPES):
        learned, oracle = TOOLS[int(np.argmax(Q[t]))], TOOLS[int(np.argmax(ER[t]))]
        mark = "match" if learned == oracle else "differs"
        lines.append(f"{name:15s} -> {learned:15s} ({oracle}, {mark})")
    table = "\n".join(lines)
    with open(os.path.join(RESULTS, "policy.txt"), "w") as f:
        f.write(table + "\n")

    # Learning curve vs. baseline reward levels.
    w = 20
    smooth = np.convolve(curve, np.ones(w) / w, mode="valid")
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(len(smooth)) + w, smooth, label="Q-learning router")
    for name, style in [("random", ":"), ("always_large", "--"), ("oracle", "-.")]:
        plt.axhline(results[name]["mean_reward_per_task"], ls=style,
                    lw=1.2, color="gray")
        plt.text(len(curve), results[name]["mean_reward_per_task"], f" {name}",
                 va="center", fontsize=8, color="gray")
    plt.xlabel("training episode"); plt.ylabel("mean reward per task")
    plt.title("Learned task routing: Q-learning vs. baselines")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "learning_curve.png"), dpi=150)

    print(table)
    print()
    for name, r in results.items():
        print(f"{name:13s} success={r['success_rate']:.1%} "
              f"cost/task={r['mean_cost_per_task']:.3f} "
              f"reward/task={r['mean_reward_per_task']:.3f}")


if __name__ == "__main__":
    main()
