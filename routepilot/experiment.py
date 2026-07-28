"""Training, evaluation, aggregation, and plotting for RoutePilot."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ExperimentConfig
from .policies import (
    FixedActionPolicy,
    PerTaskStaticPolicy,
    Policy,
    QLearningBandit,
    RandomPolicy,
    ThompsonSuccessPolicy,
    UCB1Policy,
)
from .simulator import Scenario, TaskRoutingSimulator


@dataclass(frozen=True)
class EvaluationMetrics:
    policy: str
    seed: int
    success_rate: float
    mean_cost_per_task: float
    mean_latency_per_task: float
    mean_reward_per_task: float
    cost_per_success: float
    mean_expected_regret: float
    total_expected_regret: float
    steps: int


@dataclass(frozen=True)
class SummaryMetrics:
    policy: str
    runs: int
    success_rate_mean: float
    success_rate_ci95: float
    mean_cost_per_task_mean: float
    mean_cost_per_task_ci95: float
    mean_latency_per_task_mean: float
    mean_latency_per_task_ci95: float
    mean_reward_per_task_mean: float
    mean_reward_per_task_ci95: float
    cost_per_success_mean: float
    cost_per_success_ci95: float
    mean_expected_regret_mean: float
    mean_expected_regret_ci95: float


def create_policies(config: ExperimentConfig, seed: int) -> dict[str, Policy]:
    env = config.environment
    expected_rewards = env.expected_reward_matrix()
    cheapest_action = int(np.argmin(env.costs))
    largest_action = int(np.argmax(env.costs))
    oracle_reward_actions = np.argmax(expected_rewards, axis=1)
    oracle_success_actions = np.argmax(env.success_probabilities, axis=1)
    return {
        "random": RandomPolicy(len(env.tools), seed + 101),
        "always_cheapest": FixedActionPolicy("always_cheapest", cheapest_action),
        "always_large": FixedActionPolicy("always_large", largest_action),
        "oracle_success": PerTaskStaticPolicy(
            "oracle_success", oracle_success_actions
        ),
        "oracle_reward": PerTaskStaticPolicy("oracle_reward", oracle_reward_actions),
        "q_learning": QLearningBandit(
            n_tasks=len(env.task_types),
            n_actions=len(env.tools),
            seed=seed + 201,
            alpha=config.q_alpha,
            epsilon_start=config.epsilon_start,
            epsilon_end=config.epsilon_end,
        ),
        "ucb1": UCB1Policy(
            n_tasks=len(env.task_types),
            n_actions=len(env.tools),
            seed=seed + 301,
            exploration=config.ucb_exploration,
        ),
        "thompson_sampling": ThompsonSuccessPolicy(env, seed + 401),
    }


def train_policy(
    simulator: TaskRoutingSimulator,
    policy: Policy,
    scenario: Scenario,
) -> np.ndarray:
    """Train one policy and return cumulative average reward by step."""
    rewards = np.zeros(scenario.steps, dtype=float)
    cumulative = 0.0
    for index, (task, success_uniform) in enumerate(
        zip(scenario.tasks, scenario.success_uniforms, strict=True)
    ):
        policy.set_progress(index / max(scenario.steps - 1, 1))
        action = policy.select_action(int(task), training=True)
        outcome = simulator.resolve(int(task), action, float(success_uniform))
        policy.update(
            int(task),
            action,
            outcome.reward,
            outcome.success,
        )
        cumulative += outcome.reward
        rewards[index] = cumulative / (index + 1)
    return rewards


def evaluate_policy(
    simulator: TaskRoutingSimulator,
    policy: Policy,
    scenario: Scenario,
    seed: int,
) -> EvaluationMetrics:
    success = 0
    total_cost = 0.0
    total_latency = 0.0
    total_reward = 0.0
    total_regret = 0.0
    for task, success_uniform in zip(
        scenario.tasks, scenario.success_uniforms, strict=True
    ):
        action = policy.select_action(int(task), training=False)
        outcome = simulator.resolve(int(task), action, float(success_uniform))
        success += int(outcome.success)
        total_cost += outcome.cost
        total_latency += outcome.latency
        total_reward += outcome.reward
        total_regret += outcome.oracle_expected_reward - outcome.expected_reward
    success_rate = success / scenario.steps
    return EvaluationMetrics(
        policy=policy.name,
        seed=seed,
        success_rate=success_rate,
        mean_cost_per_task=total_cost / scenario.steps,
        mean_latency_per_task=total_latency / scenario.steps,
        mean_reward_per_task=total_reward / scenario.steps,
        cost_per_success=(total_cost / success) if success else float("inf"),
        mean_expected_regret=total_regret / scenario.steps,
        total_expected_regret=total_regret,
        steps=scenario.steps,
    )


def run_experiment(config: ExperimentConfig, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    simulator = TaskRoutingSimulator(config.environment)
    metrics: list[EvaluationMetrics] = []
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    routing_tables: dict[str, list[np.ndarray]] = defaultdict(list)

    learned_policy_names = {"q_learning", "ucb1", "thompson_sampling"}

    for seed in range(config.seeds):
        policies = create_policies(config, seed)
        train_scenario = simulator.generate_scenario(
            config.train_steps, seed=10_000 + seed
        )
        eval_scenario = simulator.generate_scenario(
            config.eval_steps, seed=90_000 + seed
        )
        for name, policy in policies.items():
            if name in learned_policy_names:
                curves[name].append(train_policy(simulator, policy, train_scenario))
                table = policy.routing_table()
                if table is not None:
                    routing_tables[name].append(table)
            result = evaluate_policy(simulator, policy, eval_scenario, seed)
            metrics.append(result)

    summaries = summarize(metrics)
    _write_per_seed(metrics, output / "per_seed_metrics.csv")
    _write_summary(summaries, output / "summary.csv", output / "summary.json")
    _write_routing_tables(config, routing_tables, output)
    _plot_learning_curves(curves, output / "learning_curves.png")
    _plot_benchmark(summaries, output / "benchmark.png")
    _write_run_metadata(config, output / "run_config.json")
    _print_summary(summaries)


def summarize(metrics: list[EvaluationMetrics]) -> list[SummaryMetrics]:
    grouped: dict[str, list[EvaluationMetrics]] = defaultdict(list)
    for metric in metrics:
        grouped[metric.policy].append(metric)

    summaries = []
    for policy, rows in sorted(grouped.items()):
        def stat(field: str) -> tuple[float, float]:
            values = np.asarray([getattr(row, field) for row in rows], dtype=float)
            mean = float(np.mean(values))
            if values.size <= 1:
                return mean, 0.0
            ci95 = float(1.96 * np.std(values, ddof=1) / np.sqrt(values.size))
            return mean, ci95

        success_mean, success_ci = stat("success_rate")
        cost_mean, cost_ci = stat("mean_cost_per_task")
        latency_mean, latency_ci = stat("mean_latency_per_task")
        reward_mean, reward_ci = stat("mean_reward_per_task")
        cps_mean, cps_ci = stat("cost_per_success")
        regret_mean, regret_ci = stat("mean_expected_regret")
        summaries.append(
            SummaryMetrics(
                policy=policy,
                runs=len(rows),
                success_rate_mean=success_mean,
                success_rate_ci95=success_ci,
                mean_cost_per_task_mean=cost_mean,
                mean_cost_per_task_ci95=cost_ci,
                mean_latency_per_task_mean=latency_mean,
                mean_latency_per_task_ci95=latency_ci,
                mean_reward_per_task_mean=reward_mean,
                mean_reward_per_task_ci95=reward_ci,
                cost_per_success_mean=cps_mean,
                cost_per_success_ci95=cps_ci,
                mean_expected_regret_mean=regret_mean,
                mean_expected_regret_ci95=regret_ci,
            )
        )
    return summaries


def _write_per_seed(metrics: list[EvaluationMetrics], path: Path) -> None:
    rows = [asdict(metric) for metric in metrics]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(
    summaries: list[SummaryMetrics], csv_path: Path, json_path: Path
) -> None:
    rows = [asdict(summary) for summary in summaries]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)


def _write_routing_tables(
    config: ExperimentConfig,
    routing_tables: dict[str, list[np.ndarray]],
    output: Path,
) -> None:
    tools = config.environment.tools
    tasks = config.environment.task_types
    rows = []
    text_lines = ["Learned routing stability across seeds", ""]
    for policy, tables in sorted(routing_tables.items()):
        stacked = np.stack(tables)
        text_lines.append(f"[{policy}]")
        for task_index, task in enumerate(tasks):
            counts = np.bincount(stacked[:, task_index], minlength=len(tools))
            best_action = int(np.argmax(counts))
            agreement = counts[best_action] / len(tables)
            text_lines.append(
                f"{task:15s} -> {tools[best_action]:15s} "
                f"({agreement:.0%} of seeds)"
            )
            for action, tool in enumerate(tools):
                rows.append(
                    {
                        "policy": policy,
                        "task_type": task,
                        "tool": tool,
                        "seed_count": int(counts[action]),
                        "seed_fraction": float(counts[action] / len(tables)),
                    }
                )
        text_lines.append("")
    with (output / "routing_stability.txt").open("w", encoding="utf-8") as file:
        file.write("\n".join(text_lines))
    with (output / "routing_stability.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_learning_curves(curves: dict[str, list[np.ndarray]], path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for policy, runs in sorted(curves.items()):
        stacked = np.stack(runs)
        mean = np.mean(stacked, axis=0)
        step = max(1, len(mean) // 500)
        x = np.arange(len(mean))[::step] + 1
        plt.plot(x, mean[::step], label=policy)
    plt.xlabel("Training step")
    plt.ylabel("Cumulative mean reward")
    plt.title("Contextual-bandit learning curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _plot_benchmark(summaries: list[SummaryMetrics], path: Path) -> None:
    ordered = sorted(summaries, key=lambda row: row.mean_reward_per_task_mean)
    names = [row.policy for row in ordered]
    values = [row.mean_reward_per_task_mean for row in ordered]
    errors = [row.mean_reward_per_task_ci95 for row in ordered]
    plt.figure(figsize=(9, 5))
    y = np.arange(len(names))
    plt.barh(y, values, xerr=errors, capsize=3)
    plt.yticks(y, names)
    plt.xlabel("Mean reward per task (95% CI)")
    plt.title("Routing-policy benchmark across seeds")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _write_run_metadata(config: ExperimentConfig, path: Path) -> None:
    environment = config.environment
    payload = {
        "experiment": {
            "train_steps": config.train_steps,
            "eval_steps": config.eval_steps,
            "seeds": config.seeds,
            "epsilon_start": config.epsilon_start,
            "epsilon_end": config.epsilon_end,
            "q_alpha": config.q_alpha,
            "ucb_exploration": config.ucb_exploration,
        },
        "environment": {
            "task_types": list(environment.task_types),
            "tools": list(environment.tools),
            "task_probabilities": environment.task_probabilities.tolist(),
            "success_probabilities": environment.success_probabilities.tolist(),
            "costs": environment.costs.tolist(),
            "latencies": environment.latencies.tolist(),
            "reward": asdict(environment.reward),
        },
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _print_summary(summaries: list[SummaryMetrics]) -> None:
    print("\nRoutePilot benchmark")
    print("=" * 106)
    print(
        f"{'policy':20s} {'success':>15s} {'cost/task':>15s} "
        f"{'reward/task':>15s} {'regret/task':>15s}"
    )
    print("-" * 106)
    for row in sorted(
        summaries, key=lambda item: item.mean_reward_per_task_mean, reverse=True
    ):
        print(
            f"{row.policy:20s} "
            f"{row.success_rate_mean:7.2%} ± {row.success_rate_ci95:5.2%} "
            f"{row.mean_cost_per_task_mean:8.3f} ± {row.mean_cost_per_task_ci95:5.3f} "
            f"{row.mean_reward_per_task_mean:8.3f} ± {row.mean_reward_per_task_ci95:5.3f} "
            f"{row.mean_expected_regret_mean:8.3f} ± {row.mean_expected_regret_ci95:5.3f}"
        )
