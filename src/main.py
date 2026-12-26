"""Train the neural policy, then compare it with the baseline on unseen weeks.

Usage:
    uv run python src/main.py
    uv run python src/main.py --steps 300 --seed 1
"""

import argparse

import torch

from data import DEV_END, TEST_END, load_data
from simulator import Result
from train import cost_per_unit, evaluate, train_neural_policy, tune_order_up_to


def print_row(name: str, result: Result) -> None:
    """Print one policy's costs, and the share of demand it managed to serve."""
    costs = [result.lost_margin, result.spoilage, result.holding, result.cost]
    columns = "".join(f"{cost.sum().item():>13,.0f}" for cost in costs)
    served = (result.sales.sum() / result.demand.sum()).item()
    print(f"{name:<14}{columns}{cost_per_unit(result).item():>11.4f}{served:>9.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200, help="training steps")
    parser.add_argument("--seed", type=int, default=0, help="initial network weights")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    data = load_data()
    baseline = tune_order_up_to(data)
    neural = train_neural_policy(data, args.steps)

    # The test weeks are used here for the first and only time.
    baseline_result = evaluate(baseline, data, DEV_END, TEST_END)
    neural_result = evaluate(neural, data, DEV_END, TEST_END)

    print(f"\nTest weeks {DEV_END}-{TEST_END - 1}")
    headers = ["lost margin", "spoilage", "holding", "total cost"]
    print(" " * 14 + "".join(f"{h:>13}" for h in headers) + "  cost/unit   served")
    print_row("Order-up-to", baseline_result)
    print_row("Neural (HDPO)", neural_result)
    saving = 1 - cost_per_unit(neural_result) / cost_per_unit(baseline_result)
    print(f"\nThe neural policy costs {saving.item():.1%} less than the baseline.")


if __name__ == "__main__":
    main()
