import numpy as np
import pandas as pd

from baselines import (
    baseline_forecast_frame,
    moving_average_point,
    residual_quantile_forecast,
    seasonal_naive_point,
)
from feature_engineering import prepare_data_for_training
from synthetic_data import generate_synthetic_retail_panel


def test_seasonal_naive_repeats_last_season():
    history = np.arange(1, 9, dtype=float)
    preds = seasonal_naive_point(history, horizon=4, season_length=4)
    np.testing.assert_allclose(preds, [5, 6, 7, 8])


def test_seasonal_naive_falls_back_when_history_is_short():
    history = np.array([3.0, 4.0, 5.0])
    preds = seasonal_naive_point(history, horizon=2, season_length=52)
    np.testing.assert_allclose(preds, [5.0, 5.0])


def test_moving_average_uses_only_recent_history():
    history = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0])
    preds = moving_average_point(history, horizon=3, window=4)
    np.testing.assert_allclose(preds, [10.0, 10.0, 10.0])


def test_baseline_quantiles_are_ordered_and_non_negative():
    history = np.array([8, 9, 7, 10, 12, 11, 9, 13, 12, 14], dtype=float)
    preds = residual_quantile_forecast(history, horizon=4, method="moving_average", window=4)
    assert np.all(preds["p10"] >= 0)
    assert np.all(preds["p10"] <= preds["p50"] + 1e-9)
    assert np.all(preds["p50"] <= preds["p90"] + 1e-9)


def test_baseline_forecast_frame_ignores_post_origin_actuals():
    processed = generate_synthetic_retail_panel(n_stores=1, n_skus=1, n_weeks=36, seed=3)
    features = prepare_data_for_training.fn(processed)
    features["date"] = pd.to_datetime(features["date"])
    origin = features["date"].sort_values().unique()[-5]
    honest = baseline_forecast_frame(features, origin, horizon=4, method="moving_average")

    leaked = features.copy()
    leaked.loc[leaked["date"] > origin, "units_sold"] = 9999
    still_honest = baseline_forecast_frame(leaked, origin, horizon=4, method="moving_average")
    np.testing.assert_allclose(honest["p50"], still_honest["p50"])
    assert not np.allclose(honest["actual"], still_honest["actual"])
