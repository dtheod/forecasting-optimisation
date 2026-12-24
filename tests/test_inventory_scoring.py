import pandas as pd

from inventory_scoring import realized_inventory_cost, stockout_penalty
from optimization import InventoryOptimizer


def _toy_features():
    dates = pd.date_range("2024-01-01", periods=2, freq="W-MON")
    rows = []
    for date in dates:
        rows.append(
            {
                "series_id": "S1_SKU1",
                "date": date,
                "unit_cost": 5.0,
                "holding_cost_per_unit_week": 1.0,
                "spoilage_rate_per_week": 0.0,
                "sell_price": 10.0,
                "lead_time_weeks": 0,
                "on_hand_start": 0.0,
                "moq": 1,
                "case_pack": 1,
                "capacity_units": 1000,
            }
        )
    return pd.DataFrame(rows)


def test_stockout_penalty_matches_optimizer_rule():
    assert stockout_penalty(10.0, 5.0) == 15.0
    assert stockout_penalty(0.0, 5.0) == 10.0


def test_realized_cost_charges_holding_when_order_exceeds_demand():
    features = _toy_features()
    dates = features["date"].unique()
    orders = pd.DataFrame(
        {
            "item_id": ["S1_SKU1", "S1_SKU1"],
            "date": dates,
            "order_units": [10.0, 0.0],
        }
    )
    actuals = pd.DataFrame(
        {
            "series_id": ["S1_SKU1", "S1_SKU1"],
            "date": dates,
            "actual": [4.0, 4.0],
        }
    )
    scored = realized_inventory_cost(orders, actuals, features)
    # Week 1: arrive 10, sell 4, end 6, purchase 50, holding 6
    # Week 2: arrive 0, sell 4, end 2, purchase 0, holding 2
    assert scored["purchase_cost"] == 50.0
    assert scored["holding_cost"] == 8.0
    assert scored["stockout_cost"] == 0.0
    assert scored["total_inventory_cost"] == 58.0


def test_realized_cost_charges_stockout_penalty_on_unfilled_demand():
    features = _toy_features()
    dates = features["date"].unique()
    orders = pd.DataFrame(
        {
            "item_id": ["S1_SKU1", "S1_SKU1"],
            "date": dates,
            "order_units": [1.0, 0.0],
        }
    )
    actuals = pd.DataFrame(
        {
            "series_id": ["S1_SKU1", "S1_SKU1"],
            "date": dates,
            "actual": [4.0, 0.0],
        }
    )
    scored = realized_inventory_cost(orders, actuals, features)
    # Lost 3 units * 1.5 * price 10 = 45; purchase 5
    assert scored["lost_units"] == 3.0
    assert scored["stockout_cost"] == 45.0
    assert scored["purchase_cost"] == 5.0
    assert scored["holding_cost"] == 0.0


def test_milp_rejects_forecast_dates_that_miss_the_feature_calendar():
    features = _toy_features()
    forecast = pd.DataFrame(
        {
            "item_id": ["S1_SKU1", "S1_SKU1"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-09"]),
            "mean_prediction": [6.0, 6.0],
            "actual": [5.0, 5.0],
        }
    )
    from inventory_scoring import plan_orders_with_milp
    import pytest

    with pytest.raises(ValueError, match="do not align"):
        plan_orders_with_milp(forecast, features, horizon_weeks=2)


def test_milp_produces_orders_for_a_simple_forecast():
    features = _toy_features()
    features["on_hand_start"] = 2.0
    forecast = pd.DataFrame(
        {
            "item_id": ["S1_SKU1", "S1_SKU1"],
            "date": features["date"],
            "mean_prediction": [6.0, 6.0],
            "actual": [5.0, 5.0],
        }
    )
    optimizer = InventoryOptimizer(forecast, features)
    orders = optimizer.optimize_store("S1", weeks=2)
    assert not orders.empty
    assert set(orders["item_id"]) == {"S1_SKU1"}
    scored = realized_inventory_cost(orders, forecast, features)
    assert scored["total_inventory_cost"] >= 0
