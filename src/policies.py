"""Two ways to decide how much to order: a classic rule and a neural network."""

import torch
from torch import nn

from data import InventoryData
from simulator import MAX_LEAD_TIME, State

LOOKBACK = 8  # weeks of past demand a policy may look at


def recent_demand(data: InventoryData, week: int) -> torch.Tensor:
    """Demand in the LOOKBACK weeks *before* `week`, never `week` itself."""
    return data.demand[:, week - LOOKBACK : week]


class OrderUpToPolicy:
    """The textbook rule, used as the baseline to beat.

    Keep enough stock (on the shelf plus in transit) to cover demand until the
    next order could arrive, times a safety multiplier. Order the difference.
    """

    def __init__(self, multiplier: torch.Tensor):
        self.multiplier = multiplier  # one per series, tuned in train.py

    def __call__(self, state: State, data: InventoryData, week: int) -> torch.Tensor:
        weeks_to_cover = data.lead_time + 1
        target = self.multiplier * recent_demand(data, week).mean(dim=1) * weeks_to_cover
        stock = state.on_hand + state.in_transit.sum(dim=1)
        return torch.relu(target - stock)  # relu: never order a negative amount


class NeuralPolicy(nn.Module):
    """A small network that maps what we know this week to an order.

    One network serves every store and SKU. It can do that because quantities
    are divided by the series' typical demand, so "2.0" means "two weeks' worth"
    for both a slow and a fast seller. The output is scaled back at the end.
    """

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        # The inputs listed in features(): stock, demand, promotions, SKU facts.
        n_features = (1 + MAX_LEAD_TIME) + LOOKBACK + (MAX_LEAD_TIME + 1) + 7
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1),
            nn.Softplus(),  # a smooth function whose output is always positive
        )

    def features(self, state: State, data: InventoryData, week: int) -> torch.Tensor:
        """Collect only what a planner would really know at the start of `week`."""
        scale = data.typical_demand[:, None]
        # Promotions are planned ahead, so upcoming ones are fair to use. Past
        # the end of the data we assume there are none.
        promo = data.promo[:, week : week + MAX_LEAD_TIME + 1]
        promo = nn.functional.pad(promo, (0, MAX_LEAD_TIME + 1 - promo.shape[1]))
        # Facts about the SKU, with costs relative to its unit cost.
        sku_facts = torch.stack(
            [
                data.lead_time,
                data.spoilage_rate,
                data.margin[:, week] / data.unit_cost,
                data.holding_cost / data.unit_cost,
                data.min_order / data.typical_demand,
                data.case_pack / data.typical_demand,
                torch.log(data.typical_demand),
            ],
            dim=1,
        )
        return torch.cat(
            [
                state.on_hand[:, None] / scale,
                state.in_transit / scale,
                recent_demand(data, week) / scale,
                promo,
                sku_facts,
            ],
            dim=1,
        )

    def forward(self, state: State, data: InventoryData, week: int) -> torch.Tensor:
        weeks_of_demand = self.network(self.features(state, data, week)).squeeze(1)
        return weeks_of_demand * data.typical_demand
