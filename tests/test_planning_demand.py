import pandas as pd
import pytest

from inventory_scoring import realized_inventory_cost, stockout_penalty
from optimization import InventoryOptimizer
from planning_demand import (
    critical_ratio_from_costs,
    interpolate_forecast_quantile,
    leftover_overage_cost,
    newsvendor_critical_ratio,
    resolve_planning_demand,
    safety_stock_level,
)


def _toy_features(capacity=1000, sell_price=10.0, unit_cost=5.0):
    dates = pd.date_range("2024-01-01", periods=2, freq="W-MON")
    rows = []
    for date in dates:
        rows.append(
            {
                "series_id": "S1_SKU1",
                "date": date,
                "unit_cost": unit_cost,
                "holding_cost_per_unit_week": 1.0,
                "spoilage_rate_per_week": 0.0,
                "sell_price": sell_price,
                "lead_time_weeks": 0,
                "on_hand_start": 0.0,
                "moq": 1,
                "case_pack": 1,
                "capacity_units": capacity,
            }
        )
    return pd.DataFrame(rows)


def _toy_forecast():
    dates = pd.date_range("2024-01-01", periods=2, freq="W-MON")
    return pd.DataFrame(
        {
            "item_id": ["S1_SKU1", "S1_SKU1"],
            "date": dates,
            "mean_prediction": [10.0, 10.0],
            "p10": [6.0, 6.0],
            "p50": [10.0, 10.0],
            "p90": [16.0, 16.0],
            "actual": [10.0, 10.0],
        }
    )


def test_in_force_stockout_penalty_is_one_point_five_times_price():
    assert stockout_penalty(10.0, 5.0) == 15.0
    assert stockout_penalty(0.0, 5.0) == 10.0


def test_prepare_data_half_price_column_is_not_the_objective_penalty():
    features = _toy_features()
    forecast = _toy_forecast()
    prepared = InventoryOptimizer(forecast, features)._prepare_data("S1")
    assert prepared["stockout_penalty"].iloc[0] == 5.0
    assert stockout_penalty(10.0, 5.0) == 15.0
    assert prepared["stockout_penalty"].iloc[0] != stockout_penalty(10.0, 5.0)


def test_critical_ratio_uses_repo_stockout_holding_and_spoilage_costs():
    row = {
        "sell_price": 10.0,
        "unit_cost": 5.0,
        "holding_cost_per_unit_week": 1.0,
        "spoilage_rate_per_week": 0.02,
    }
    cu = 15.0
    co = leftover_overage_cost(1.0, 0.02, 5.0)
    assert co == 1.1
    assert critical_ratio_from_costs(row) == pytest.approx(cu / (cu + co))
    assert newsvendor_critical_ratio(15.0, 1.1) == pytest.approx(15.0 / 16.1)


def test_interpolate_p75_and_p90_from_forecast_band():
    assert interpolate_forecast_quantile(6.0, 10.0, 16.0, 0.5) == pytest.approx(10.0)
    assert interpolate_forecast_quantile(6.0, 10.0, 16.0, 0.9) == pytest.approx(16.0)
    # (0.75 - 0.5) / 0.4 = 0.625; 10 + 0.625 * 6 = 13.75
    assert interpolate_forecast_quantile(6.0, 10.0, 16.0, 0.75) == pytest.approx(13.75)


def test_critical_ratio_above_p90_is_extrapolated_not_capped():
    # CR = 15/16.1 ≈ 0.9317; slope from p50 to p90 continues past 0.9
    q = 15.0 / 16.1
    value = interpolate_forecast_quantile(6.0, 10.0, 16.0, q)
    assert value > 16.0


def test_resolve_planning_demand_modes():
    row = {
        "mean_prediction": 11.0,
        "p10": 6.0,
        "p50": 10.0,
        "p90": 16.0,
        "sell_price": 10.0,
        "unit_cost": 5.0,
        "holding_cost_per_unit_week": 1.0,
        "spoilage_rate_per_week": 0.0,
    }
    assert resolve_planning_demand(row, "mean") == 11.0
    assert resolve_planning_demand(row, "p90") == pytest.approx(16.0)
    assert resolve_planning_demand(row, "p75") == pytest.approx(13.75)
    cr_demand = resolve_planning_demand(row, "critical_ratio")
    assert cr_demand > 16.0


def test_quantile_mode_requires_forecast_bands():
    with pytest.raises(ValueError, match="p10, p50, and p90"):
        resolve_planning_demand({"mean_prediction": 10.0}, "p90")


def test_default_mean_plan_keeps_half_mean_safety_stock():
    features = _toy_features()
    forecast = _toy_forecast()
    orders = InventoryOptimizer(forecast, features).optimize_store("S1", weeks=2)
    assert list(orders["planning_demand_mode"].unique()) == ["mean"]
    assert orders.loc[0, "order_units"] == 15.0
    assert orders.loc[0, "projected_inventory"] == 5.0
    assert orders.loc[0, "planning_demand"] == 10.0
    assert safety_stock_level(10.0, "mean") == 5.0


def test_p90_plan_does_not_scale_safety_stock_with_p90():
    features = _toy_features()
    forecast = _toy_forecast()
    orders = InventoryOptimizer(
        forecast, features, planning_demand="p90"
    ).optimize_store("S1", weeks=2)
    # Demand 16 + leftover floor 0.5 * mean 10 = 21, not 16 + 0.5 * 16 = 24.
    assert orders.loc[0, "planning_demand"] == pytest.approx(16.0)
    assert orders.loc[0, "order_units"] == 21.0
    assert orders.loc[0, "projected_inventory"] == 5.0


def test_capacity_below_safety_stock_makes_the_milp_infeasible():
    features = _toy_features(capacity=4)
    forecast = _toy_forecast()
    optimizer = InventoryOptimizer(forecast, features)
    orders = optimizer.optimize_store("S1", weeks=2)
    assert optimizer.last_status == "Infeasible"
    assert not orders.empty
    # Capacity 5 equals the 0.5 * mean leftover floor and remains feasible.
    feasible_optimizer = InventoryOptimizer(forecast, _toy_features(capacity=5))
    feasible = feasible_optimizer.optimize_store("S1", weeks=2)
    assert feasible_optimizer.last_status == "Optimal"
    assert feasible.loc[0, "projected_inventory"] == 5.0


def test_higher_quantile_plan_can_reduce_realized_stockouts():
    features = _toy_features()
    forecast = _toy_forecast()
    actuals = forecast.copy()
    actuals["actual"] = [16.0, 16.0]
    mean_orders = InventoryOptimizer(forecast, features).optimize_store("S1", weeks=2)
    p90_orders = InventoryOptimizer(
        forecast, features, planning_demand="p90"
    ).optimize_store("S1", weeks=2)
    mean_cost = realized_inventory_cost(mean_orders, actuals, features)
    p90_cost = realized_inventory_cost(p90_orders, actuals, features)
    assert p90_cost["lost_units"] < mean_cost["lost_units"]
    assert p90_cost["stockout_cost"] < mean_cost["stockout_cost"]
