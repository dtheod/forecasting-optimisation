"""Turn the raw CSV files into tensors the simulator can use.

One "series" is one SKU in one store. Everything is laid out as [series, week],
so the simulator can advance all 2,400 series at once with tensor operations.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Weeks are split by time, never at random: a policy must be judged on weeks
# that come after everything it learned from.
TRAIN_END = 52  # weeks 0-51 : learn from these
DEV_END = 65  # weeks 52-64: decide when training has gone far enough
TEST_END = 78  # weeks 65-77: final score, looked at once


@dataclass
class InventoryData:
    """Everything the simulator and the policies need to know."""

    # One value per series and week, shape [series, week].
    demand: torch.Tensor  # units customers wanted (estimated, see below)
    promo: torch.Tensor  # 1.0 if a promotion is planned, else 0.0
    margin: torch.Tensor  # profit on one sale: price that week - unit cost

    # One value per series, shape [series].
    unit_cost: torch.Tensor
    holding_cost: torch.Tensor  # cost of storing one unit for one week
    spoilage_rate: torch.Tensor  # share of leftover stock that spoils each week
    lead_time: torch.Tensor  # weeks between ordering and arrival
    case_pack: torch.Tensor  # orders are whole multiples of this
    min_order: torch.Tensor  # smallest order the supplier accepts
    initial_stock: torch.Tensor
    typical_demand: torch.Tensor  # average weekly demand in the training weeks
    sku: torch.Tensor  # integer id shared by the same SKU in every store


def estimate_demand(
    sales: np.ndarray, stockout: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Estimate demand in the weeks when the shelf ran empty.

    Sales are not demand. If a store had 5 units and sold 5, customers may have
    wanted 5 or 50. Learning from raw sales would teach a policy that empty
    shelves mean no interest, so it would order too little.

    In a stockout week we only know that demand was *at least* the sales. So we
    replace it with a random draw from the same series' weeks with higher
    demand. This is a sampling version of the Kaplan-Meier estimator, which
    survival analysis uses for the same "at least this much" problem.

    If no week is higher there is nothing to draw from and the sales value
    stays, so demand is still somewhat underestimated for items that nearly
    always sell out.
    """
    demand = sales.astype(float)
    for series in range(len(demand)):
        # Visit weeks from the highest sales to the lowest, so every week seen
        # so far is a valid donor. On ties, visit stockout weeks first: their
        # true demand is above the tied value.
        order = np.lexsort((~stockout[series], -sales[series]))
        donors: list[float] = []
        for week in order:
            if stockout[series, week] and donors:
                demand[series, week] = donors[rng.integers(len(donors))]
            donors.append(demand[series, week])
    return demand


def load_data(raw_dir: Path = RAW_DIR, seed: int = 0) -> InventoryData:
    """Read the raw files and build the tensors."""
    sales = pd.read_csv(raw_dir / "sales_history.csv")
    prices = pd.read_csv(raw_dir / "prices_promos.csv")
    skus = pd.read_csv(raw_dir / "skus.csv").merge(
        pd.read_csv(raw_dir / "suppliers.csv"), on="supplier_id"
    )

    # Pivot each weekly column into a [series, week] table. The pivots share the
    # same sorted (store, sku) index, so row i is the same series in all of them.
    weekly = sales.merge(prices, on=["store_id", "sku_id", "week_id"])

    def by_week(column: str) -> pd.DataFrame:
        return weekly.pivot(
            index=["store_id", "sku_id"], columns="week_id", values=column
        )

    units_sold = by_week("units_sold")
    stockout = by_week("stockout_flag").to_numpy() == 1

    # Estimate each split using only weeks up to its own end, so nothing about
    # the dev or test weeks can leak into the training weeks.
    rng = np.random.default_rng(seed)
    demand = np.zeros(units_sold.shape)
    for start, end in [(0, TRAIN_END), (TRAIN_END, DEV_END), (DEV_END, TEST_END)]:
        estimate = estimate_demand(
            units_sold.to_numpy()[:, :end], stockout[:, :end], rng
        )
        demand[:, start:end] = estimate[:, start:end]

    # Look up each series' SKU facts, in the same row order as the pivots.
    sku_ids = units_sold.index.get_level_values("sku_id")
    facts = skus.set_index("sku_id").loc[sku_ids]
    price = facts["sell_price"].to_numpy()[:, None] * by_week("price_multiplier")
    margin = price - facts["unit_cost"].to_numpy()[:, None]

    # The minimum order must itself be a whole number of case packs.
    min_order = np.ceil(facts["moq"] / facts["case_pack"]) * facts["case_pack"]

    def tensor(values) -> torch.Tensor:
        return torch.tensor(np.asarray(values), dtype=torch.float32)

    return InventoryData(
        demand=tensor(demand),
        promo=tensor(by_week("promo_flag")),
        margin=tensor(margin),
        unit_cost=tensor(facts["unit_cost"]),
        holding_cost=tensor(facts["holding_cost_per_unit_week"]),
        spoilage_rate=tensor(facts["spoilage_rate_per_week"]),
        lead_time=torch.tensor(facts["lead_time_weeks"].to_numpy()),
        case_pack=tensor(facts["case_pack"]),
        min_order=tensor(min_order),
        initial_stock=tensor(by_week("on_hand_start")[0]),
        # At least 1, because the policy divides by this number.
        typical_demand=tensor(demand[:, :TRAIN_END].mean(axis=1).clip(min=1.0)),
        sku=torch.tensor(pd.factorize(sku_ids)[0]),
    )
