import pandas as pd

from backtest import (
    rolling_origins,
    run_baseline_backtest,
    score_forecast_frame,
    score_forecasts_by_planning_demand,
    summarize_folds,
    summarize_planning_folds,
)
from feature_engineering import prepare_data_for_training
from metrics import mean_pinball_loss, pinball_loss, wape
from synthetic_data import generate_synthetic_retail_panel


def test_wape_and_pinball_on_perfect_forecast():
    y = [10.0, 20.0, 30.0]
    assert wape(y, y) == 0.0
    assert pinball_loss(y, y, 0.5) == 0.0
    assert mean_pinball_loss(y, {0.1: y, 0.5: y, 0.9: y}) == 0.0


def test_wape_matches_manual_calculation():
    y_true = [10.0, 0.0, 10.0]
    y_pred = [8.0, 1.0, 12.0]
    # |2| + |1| + |2| = 5; denom = 20
    assert abs(wape(y_true, y_pred) - 0.25) < 1e-12


def test_rolling_origins_are_strictly_before_horizon():
    dates = pd.date_range("2024-01-01", periods=40, freq="W-MON")
    origins = rolling_origins(dates, horizon=4, n_origins=3, min_history=16)
    assert len(origins) == 3
    last_allowed = dates[-5]
    assert max(origins) <= last_allowed
    assert origins == sorted(origins)


def test_baseline_rolling_origin_backtest_returns_accuracy_and_cost():
    processed = generate_synthetic_retail_panel(n_stores=2, n_skus=1, n_weeks=40, seed=11)
    features = prepare_data_for_training.fn(processed)
    features["date"] = pd.to_datetime(features["date"])
    folds, forecasts = run_baseline_backtest(
        features, horizon=4, n_origins=2, min_history=20
    )
    assert set(folds["method"]) == {"seasonal_naive", "moving_average"}
    assert folds["wape"].notna().all()
    assert folds["pinball_loss"].notna().all()
    assert folds["total_inventory_cost"].notna().all()
    assert (folds["total_inventory_cost"] >= 0).all()
    summary = summarize_folds(folds)
    assert len(summary) == 2
    scored = score_forecast_frame(forecasts[forecasts["method"] == "moving_average"])
    assert scored["wape"] >= 0


def test_same_forecasts_can_be_rescored_under_planning_demand_modes():
    processed = generate_synthetic_retail_panel(n_stores=1, n_skus=1, n_weeks=36, seed=3)
    features = prepare_data_for_training.fn(processed)
    features["date"] = pd.to_datetime(features["date"])
    _, forecasts = run_baseline_backtest(
        features,
        horizon=4,
        n_origins=1,
        min_history=20,
        methods=("moving_average",),
    )
    planning_folds = score_forecasts_by_planning_demand(
        forecasts, features, horizon=4
    )
    assert set(planning_folds["planning_demand"]) == {
        "mean",
        "critical_ratio",
        "p75",
        "p90",
    }
    assert planning_folds["wape"].nunique() == 1
    summary = summarize_planning_folds(planning_folds)
    assert len(summary) == 4
    assert summary["total_inventory_cost"].notna().all()
