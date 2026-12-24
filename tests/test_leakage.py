import numpy as np
import pandas as pd

from feature_engineering import prepare_data_for_training
from forecasting import (
    KNOWN_FUTURE_DYNAMIC_COLS,
    LEAKY_DYNAMIC_COLS,
    PAST_ONLY_DYNAMIC_COLS,
    build_listdataset,
    get_feature_configuration,
)
from synthetic_data import generate_synthetic_retail_panel


def _feature_frame():
    processed = generate_synthetic_retail_panel(n_stores=1, n_skus=1, n_weeks=40, seed=7)
    features = prepare_data_for_training.fn(processed)
    features["date"] = pd.to_datetime(features["date"])
    return features.sort_values(["series_id", "date"]).reset_index(drop=True)


def test_default_dynamic_features_exclude_past_only_columns():
    features = _feature_frame()
    cols, *_ = get_feature_configuration.fn(features)
    for leak_col in PAST_ONLY_DYNAMIC_COLS:
        assert leak_col not in cols
    for known_col in KNOWN_FUTURE_DYNAMIC_COLS:
        if known_col in features.columns:
            assert known_col in cols


def test_leaky_configuration_still_contains_sales_and_stockout_features():
    features = _feature_frame()
    cols, *_ = get_feature_configuration.fn(
        features, include_leaky_future_covariates=True
    )
    assert "units_sold_lag_1" in cols
    assert "stockout_flag" in cols
    assert set(LEAKY_DYNAMIC_COLS).issubset(set(cols) | set(LEAKY_DYNAMIC_COLS) - set(features.columns))


def test_mutating_future_sales_does_not_change_known_future_covariates():
    processed = generate_synthetic_retail_panel(n_stores=1, n_skus=1, n_weeks=40, seed=7)
    features = prepare_data_for_training.fn(processed)
    features["date"] = pd.to_datetime(features["date"])
    features = features.sort_values(["series_id", "date"]).reset_index(drop=True)

    horizon = 4
    origin_date = features["date"].sort_values().unique()[-horizon - 1]
    mutated_processed = processed.copy()
    future_mask = pd.to_datetime(mutated_processed["date"]) > origin_date
    mutated_processed.loc[future_mask, "units_sold"] = (
        mutated_processed.loc[future_mask, "units_sold"] + 250
    )
    mutated_processed.loc[future_mask, "stockout_flag"] = 1
    mutated = prepare_data_for_training.fn(mutated_processed)
    mutated["date"] = pd.to_datetime(mutated["date"])
    mutated = mutated.sort_values(["series_id", "date"]).reset_index(drop=True)

    fixed_cols, *_ = get_feature_configuration.fn(features)
    leaky_cols, *_ = get_feature_configuration.fn(
        features, include_leaky_future_covariates=True
    )

    original_fixed = list(
        build_listdataset.fn(
            features, "units_sold", "date", "series_id", fixed_cols, [], [], "W-MON"
        )
    )[0]["feat_dynamic_real"]
    mutated_fixed = list(
        build_listdataset.fn(
            mutated, "units_sold", "date", "series_id", fixed_cols, [], [], "W-MON"
        )
    )[0]["feat_dynamic_real"]
    np.testing.assert_allclose(original_fixed[:, -horizon:], mutated_fixed[:, -horizon:])

    original_leaky = list(
        build_listdataset.fn(
            features, "units_sold", "date", "series_id", leaky_cols, [], [], "W-MON"
        )
    )[0]["feat_dynamic_real"]
    mutated_leaky = list(
        build_listdataset.fn(
            mutated, "units_sold", "date", "series_id", leaky_cols, [], [], "W-MON"
        )
    )[0]["feat_dynamic_real"]
    assert not np.allclose(original_leaky[:, -horizon:], mutated_leaky[:, -horizon:])


def test_lag_and_window_features_are_past_only_within_a_series():
    features = _feature_frame()
    series = features[features["series_id"] == features["series_id"].iloc[0]].sort_values("date")
    sales = series["units_sold"].to_numpy()
    lag1 = series["units_sold_lag_1"].to_numpy()
    # After the filled initial rows, lag 1 equals the previous week's sales.
    np.testing.assert_allclose(lag1[1:], sales[:-1])
    window_mean = series["units_sold_window_4_mean"].to_numpy()
    # WindowFeatures shifts by one period, so the mean at t uses sales[t-4:t].
    for t in range(4, len(series)):
        expected = sales[t - 4 : t].mean()
        assert abs(window_mean[t] - expected) < 1e-6
