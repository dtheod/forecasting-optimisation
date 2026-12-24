"""Inventory-aware scoring using the repository MILP and cost terms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from optimization import InventoryOptimizer


def stockout_penalty(sell_price: float, unit_cost: float) -> float:
    """Match ``InventoryOptimizer.optimize_store`` stockout cost logic."""
    if sell_price <= 0:
        return float(unit_cost) * 2.0
    return float(sell_price) * 1.5


def realized_inventory_cost(
    orders: pd.DataFrame,
    actuals: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, float]:
    """Replay MILP orders against *actual* demand and score realized costs.

    Cost terms match the MILP objective:
    purchase + holding + spoilage + stockout penalty.
    """
    orders = orders.copy()
    actuals = actuals.copy()
    features = features.copy()
    orders["date"] = pd.to_datetime(orders["date"])
    actuals["date"] = pd.to_datetime(actuals["date"])
    features["date"] = pd.to_datetime(features["date"])

    if "item_id" not in orders.columns and "series_id" in orders.columns:
        orders["item_id"] = orders["series_id"]
    if "series_id" not in actuals.columns and "item_id" in actuals.columns:
        actuals["series_id"] = actuals["item_id"]

    purchase = holding = spoilage = stockout = 0.0
    lost_units = 0.0

    for item_id, item_orders in orders.groupby("item_id"):
        item_orders = item_orders.sort_values("date")
        item_actuals = actuals[actuals["series_id"] == item_id].sort_values("date")
        item_feat = features[features["series_id"] == item_id].sort_values("date")
        if item_actuals.empty or item_feat.empty:
            continue

        feat_by_date = item_feat.set_index("date")
        actual_by_date = item_actuals.set_index("date")
        first_date = item_orders["date"].iloc[0]
        first_feat = feat_by_date.loc[first_date] if first_date in feat_by_date.index else item_feat.iloc[0]
        if isinstance(first_feat, pd.DataFrame):
            first_feat = first_feat.iloc[0]

        lead_time = int(first_feat.get("lead_time_weeks", 0) or 0)
        on_hand = float(first_feat.get("on_hand_start", 0.0) or 0.0)
        order_units = item_orders["order_units"].to_numpy(dtype=float)
        dates = list(item_orders["date"])

        for t_idx, date in enumerate(dates):
            feat = feat_by_date.loc[date] if date in feat_by_date.index else first_feat
            if isinstance(feat, pd.DataFrame):
                feat = feat.iloc[0]
            actual_row = actual_by_date.loc[date] if date in actual_by_date.index else None
            if actual_row is None:
                demand = 0.0
            elif isinstance(actual_row, pd.DataFrame):
                demand = float(actual_row["actual"].iloc[0] if "actual" in actual_row else actual_row["units_sold"].iloc[0])
            else:
                demand = float(actual_row["actual"] if "actual" in actual_row else actual_row["units_sold"])

            arrival = order_units[t_idx - lead_time] if t_idx >= lead_time else 0.0
            available = on_hand + arrival
            met = min(available, demand)
            lost = max(demand - met, 0.0)
            ending = available - met

            unit_cost = float(feat.get("unit_cost", 0.0) or 0.0)
            holding_cost = float(feat.get("holding_cost_per_unit_week", 0.0) or 0.0)
            spoilage_rate = float(feat.get("spoilage_rate_per_week", 0.0) or 0.0)
            sell_price = float(feat.get("sell_price", 0.0) or 0.0)
            penalty = stockout_penalty(sell_price, unit_cost)

            purchase += float(order_units[t_idx]) * unit_cost
            holding += ending * holding_cost
            spoilage += ending * spoilage_rate * unit_cost
            stockout += lost * penalty
            lost_units += lost
            on_hand = ending

    total = purchase + holding + spoilage + stockout
    return {
        "purchase_cost": float(purchase),
        "holding_cost": float(holding),
        "spoilage_cost": float(spoilage),
        "stockout_cost": float(stockout),
        "lost_units": float(lost_units),
        "total_inventory_cost": float(total),
    }


def plan_orders_with_milp(
    forecast_df: pd.DataFrame,
    features: pd.DataFrame,
    horizon_weeks: int,
) -> pd.DataFrame:
    """Solve the repository MILP for every store using the supplied forecasts."""
    forecast_df = forecast_df.copy()
    if "item_id" not in forecast_df.columns:
        forecast_df["item_id"] = forecast_df["series_id"]
    forecast_df["date"] = pd.to_datetime(forecast_df["date"])
    feature_dates = set(pd.to_datetime(features["date"]))
    missing = set(forecast_df["date"]) - feature_dates
    if missing:
        raise ValueError(
            "Forecast dates do not align with feature calendar dates: "
            f"{sorted(missing)[:5]}"
        )
    optimizer = InventoryOptimizer(forecast_df, features)
    return optimizer.optimize_all(horizon_weeks=horizon_weeks)


def score_forecast_inventory_cost(
    forecast_df: pd.DataFrame,
    features: pd.DataFrame,
    horizon_weeks: int,
) -> dict[str, float]:
    """Plan with the MILP on the forecast, then score realized inventory cost."""
    orders = plan_orders_with_milp(forecast_df, features, horizon_weeks)
    if orders.empty:
        return {
            "purchase_cost": np.nan,
            "holding_cost": np.nan,
            "spoilage_cost": np.nan,
            "stockout_cost": np.nan,
            "lost_units": np.nan,
            "total_inventory_cost": np.nan,
        }
    actuals = forecast_df.copy()
    if "series_id" not in actuals.columns:
        actuals["series_id"] = actuals["item_id"]
    return realized_inventory_cost(orders, actuals, features)
