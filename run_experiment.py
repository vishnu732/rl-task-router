"""Command-line entry point for the RoutePilot benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from routepilot.config import load_config
from routepilot.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark contextual-bandit policies for AI task routing."
    )
    parser.add_argument(
        "--config",
        default="configs/default.json",
        help="Path to the JSON experiment configuration.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the output directory from the configuration.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output = Path(args.output_dir or config.output_dir)
    run_experiment(config, output)


if __name__ == "__main__":
    main()
