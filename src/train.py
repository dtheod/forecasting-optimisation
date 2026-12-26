"""Fit both policies on the training weeks."""

import copy

import torch

from data import DEV_END, TRAIN_END, InventoryData
from policies import LOOKBACK, NeuralPolicy, OrderUpToPolicy
from simulator import Policy, Result, simulate

WARM_UP = 8  # unscored weeks at the start of every simulation


def cost_per_unit(result: Result) -> torch.Tensor:
    """Total cost divided by total demand: one number to compare policies."""
    return result.cost.sum() / result.demand.sum()


def evaluate(policy: Policy, data: InventoryData, start: int, end: int) -> Result:
    """Score a policy on weeks `start` to `end`, warming up just before them."""
    with torch.no_grad():  # no learning here, so skip the gradient bookkeeping
        return simulate(policy, data, start - WARM_UP, end, WARM_UP)


def tune_order_up_to(data: InventoryData) -> OrderUpToPolicy:
    """Find the best safety multiplier for each SKU by trying a grid of values.

    It may use the training and dev weeks, the same weeks the neural policy sees.
    """
    multipliers = torch.arange(0.0, 4.01, 0.25)
    n_skus = int(data.sku.max()) + 1
    costs = []
    for multiplier in multipliers:
        policy = OrderUpToPolicy(multiplier.expand(len(data.sku)))
        cost = evaluate(policy, data, LOOKBACK + WARM_UP, DEV_END).cost
        # Add up each SKU's cost over all stores.
        costs.append(torch.zeros(n_skus).index_add(0, data.sku, cost))
    best = torch.stack(costs).argmin(dim=0)  # best grid position per SKU
    return OrderUpToPolicy(multipliers[best][data.sku])


def train_neural_policy(
    data: InventoryData, steps: int, learning_rate: float = 3e-3
) -> NeuralPolicy:
    """Train the network with HDPO.

    PPO would try random orders, see which did well, and nudge the policy that
    way. We do not need to guess: the simulator is differentiable, so backward()
    tells us directly how each weight affects the simulated cost. (Order rounding
    is the one approximation, see to_valid_order.)
    """
    policy = NeuralPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    best_cost, best_weights = float("inf"), policy.state_dict()

    for step in range(steps):
        # 1. Replay the training weeks with the current policy.
        loss = cost_per_unit(simulate(policy, data, LOOKBACK, TRAIN_END, WARM_UP))
        # 2. Send the cost back through every week to every weight.
        optimizer.zero_grad()
        loss.backward()
        # 3. Limit the step size, since gradients through many weeks can spike.
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        # 4. Keep the version that does best on weeks it was not trained on.
        dev_cost = cost_per_unit(evaluate(policy, data, TRAIN_END, DEV_END)).item()
        if dev_cost < best_cost:
            best_cost, best_weights = dev_cost, copy.deepcopy(policy.state_dict())
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  train {loss.item():.4f}  dev {dev_cost:.4f}")

    policy.load_state_dict(best_weights)
    return policy
