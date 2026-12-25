"""Planning-demand helpers for the inventory MILP.

The repository MILP historically planned against the mean forecast. This
module keeps that default and adds newsvendor / fixed-quantile alternatives
derived from the forecast p10/p50/p90 bands.

The multi-period MILP is not a single-period newsvendor problem, so the
critical-ratio quantile is a planning heuristic rather than an optimal
base-stock level.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

PLANNING_DEMAND_MODES = ("mean", "critical_ratio", "p75", "p90")
FIXED_QUANTILES = {"p75": 0.75, "p90": 0.90}


def stockout_penalty(sell_price: float, unit_cost: float) -> float:
    """Stockout penalty actually charged by the MILP and realized-cost replay.

    ``InventoryOptimizer._prepare_data`` also writes an unused
    ``stockout_penalty = sell_price * 0.5`` column. The optimizer objective,
    ``inventory_scoring.realized_inventory_cost``, and the Streamlit cost
    breakdown all use this rule instead:

    - ``1.5 * sell_price`` when a positive sell price is present
    - ``2.0 * unit_cost`` when the sell price is missing or non-positive
    """
    price = float(sell_price or 0.0)
    cost = float(unit_cost or 0.0)
    if price <= 0:
        return cost * 2.0
    return price * 1.5


def leftover_overage_cost(
    holding_cost_per_unit_week: float,
    spoilage_rate_per_week: float,
    unit_cost: float,
) -> float:
    """Weekly overage cost of one leftover unit: holding plus spoilage."""
    holding = float(holding_cost_per_unit_week or 0.0)
    spoilage = float(spoilage_rate_per_week or 0.0) * float(unit_cost or 0.0)
    return holding + spoilage


def newsvendor_critical_ratio(underage_cost: float, overage_cost: float) -> float:
    """Return Cu / (Cu + Co), clipped to (0, 1) only by the cost inputs.

    A non-positive cost sum falls back to the median (0.5).
    """
    cu = max(float(underage_cost or 0.0), 0.0)
    co = max(float(overage_cost or 0.0), 0.0)
    denom = cu + co
    if denom <= 0:
        return 0.5
    return cu / denom


def _as_finite(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return number


def interpolate_forecast_quantile(
    p10: float,
    p50: float,
    p90: float,
    quantile: float,
) -> float:
    """Piecewise-linear demand quantile from the forecast p10/p50/p90 band.

    Quantiles inside [0.1, 0.9] are interpolated on the two segments
    [0.1, 0.5] and [0.5, 0.9]. Values above 0.9 are extrapolated with the
    p50-to-p90 slope so a high critical ratio is not silently capped at p90.
    Values below 0.1 use p10. The result is clipped at zero.

    Noisy bands are repaired to be non-decreasing before interpolation.
    """
    q = float(quantile)
    lo = max(_as_finite(p10), 0.0)
    mid = max(_as_finite(p50), 0.0)
    hi = max(_as_finite(p90), 0.0)
    mid = max(mid, lo)
    hi = max(hi, mid)

    if q <= 0.1:
        value = lo
    elif q <= 0.5:
        weight = (q - 0.1) / 0.4
        value = lo + weight * (mid - lo)
    else:
        weight = (q - 0.5) / 0.4
        value = mid + weight * (hi - mid)
    return float(max(value, 0.0))


def critical_ratio_from_costs(row: Mapping) -> float:
    """Critical ratio from the repo stockout, holding, and spoilage costs."""
    cu = stockout_penalty(row.get("sell_price", 0.0), row.get("unit_cost", 0.0))
    co = leftover_overage_cost(
        row.get("holding_cost_per_unit_week", 0.0),
        row.get("spoilage_rate_per_week", 0.0),
        row.get("unit_cost", 0.0),
    )
    return newsvendor_critical_ratio(cu, co)


def resolve_planning_demand(row: Mapping, mode: str = "mean") -> float:
    """Return the demand quantity the MILP should plan against."""
    mode = str(mode or "mean")
    if mode not in PLANNING_DEMAND_MODES:
        raise ValueError(
            f"Unknown planning demand mode {mode!r}. "
            f"Expected one of {PLANNING_DEMAND_MODES}."
        )

    mean = max(_as_finite(row.get("mean_prediction", 0.0)), 0.0)
    if mode == "mean":
        return mean

    missing = [col for col in ("p10", "p50", "p90") if col not in row or pd.isna(row.get(col))]
    if missing:
        raise ValueError(
            f"Planning demand mode {mode!r} requires forecast columns p10, p50, and p90; "
            f"missing {missing}."
        )

    p10 = row.get("p10")
    p50 = row.get("p50")
    p90 = row.get("p90")
    if mode == "critical_ratio":
        quantile = critical_ratio_from_costs(row)
    else:
        quantile = FIXED_QUANTILES[mode]
    return interpolate_forecast_quantile(p10, p50, p90, quantile)


def safety_stock_level(mean_forecast: float, planning_mode: str = "mean") -> float:
    """Ending-inventory floor used by the MILP.

    The original model requires leftover inventory of ``0.5 * planning_forecast``.
    Under the default mean plan that is ``0.5 * mean``. If a higher quantile
    were substituted into the same rule, the 50% leftover would scale with the
    already-buffered quantile and count the buffer twice. Quantile modes
    therefore keep the leftover floor at ``0.5 * mean``.
    """
    _ = planning_mode  # documented for callers; the floor is always mean-based
    return max(_as_finite(mean_forecast), 0.0) * 0.5
