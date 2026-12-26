"""A differentiable inventory simulator: the "environment" in RL terms.

Each week, for every series at once:

1. The policy sees the state and places an order.
2. Customers arrive. We sell what we can; unmet demand is lost.
3. Some of the leftover stock spoils, and the rest is carried over.
4. Next week starts with the delivery that is due.

Every step is an ordinary PyTorch operation. PyTorch can therefore work out how
the total cost would change if any order had been slightly larger or smaller.
That is the idea behind HDPO (see README.md).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from data import InventoryData

MAX_LEAD_TIME = 3  # longest supplier lead time in the data, in weeks


@dataclass
class State:
    """What we have and what is on its way: all a policy knows about stock."""

    on_hand: torch.Tensor  # units on the shelf now, [series]
    in_transit: torch.Tensor  # column 0 arrives next week, [series, MAX_LEAD_TIME]


# A policy maps (state, data, current week) to the units it wants to order.
Policy = Callable[[State, InventoryData, int], torch.Tensor]


@dataclass
class Result:
    """Totals per series over the scored weeks, each of shape [series]."""

    lost_margin: torch.Tensor  # profit missed because the shelf was empty
    spoilage: torch.Tensor  # purchase cost of units that spoiled
    holding: torch.Tensor  # cost of storing leftovers
    demand: torch.Tensor  # units wanted
    sales: torch.Tensor  # units sold

    @property
    def cost(self) -> torch.Tensor:
        """What we minimise (the negative of the RL "reward").

        Selling every unit wanted, with no waste, would earn margin * demand.
        These three terms are exactly what falls short of that ideal, so
        minimising them is the same as maximising profit.
        """
        return self.lost_margin + self.spoilage + self.holding


def to_valid_order(wanted: torch.Tensor, data: InventoryData) -> torch.Tensor:
    """Round a wanted quantity to one the supplier accepts.

    Suppliers take whole case packs and nothing under a minimum. Rounding is a
    staircase: its slope is zero almost everywhere, so no gradient would reach
    the policy. The "straight-through" trick uses the rounded value going
    forward, but pretends no rounding happened when computing gradients.
    """
    packs = torch.round(wanted / data.case_pack) * data.case_pack
    valid = torch.where(
        wanted < data.min_order / 2,  # nearer to ordering nothing
        torch.zeros_like(wanted),
        torch.maximum(packs, data.min_order),
    )
    # The value is `valid`. detach() hides the correction from the gradient.
    return wanted + (valid - wanted).detach()


def simulate(
    policy: Policy, data: InventoryData, start: int, end: int, warm_up: int
) -> Result:
    """Run a policy from week `start` up to, but not including, week `end`.

    The first `warm_up` weeks are simulated but not scored. They wash out the
    starting stock, which the policy did not choose.
    """
    state = State(
        on_hand=data.initial_stock,
        in_transit=torch.zeros(len(data.initial_stock), MAX_LEAD_TIME),
    )
    # A 1 in the column where a new order joins the queue: lead time 1 is column 0.
    order_slot = torch.nn.functional.one_hot(data.lead_time - 1, MAX_LEAD_TIME)

    weekly_totals = []
    for week in range(start, end):
        order = to_valid_order(policy(state, data, week), data)

        # Serve customers. minimum() passes gradient to whichever side limits
        # sales, which is how the policy learns if it had too little stock.
        demand = data.demand[:, week]
        sales = torch.minimum(state.on_hand, demand)
        leftover = state.on_hand - sales
        spoiled = leftover * data.spoilage_rate

        if week >= start + warm_up:
            lost_margin = (demand - sales) * data.margin[:, week]
            spoilage = spoiled * data.unit_cost
            holding = leftover * data.holding_cost
            weekly_totals.append(
                torch.stack([lost_margin, spoilage, holding, demand, sales])
            )

        # Put the order in the queue, then move time forward by one week:
        # column 0 is delivered and the other columns shift left.
        queue = state.in_transit + order[:, None] * order_slot
        state = State(
            on_hand=leftover - spoiled + queue[:, 0],
            in_transit=torch.nn.functional.pad(queue[:, 1:], (0, 1)),
        )

    return Result(*torch.stack(weekly_totals).sum(dim=0))
