"""Honest univariate baselines for rolling-origin evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


def _as_float_array(history) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if values.ndim != 1:
        raise ValueError("history must be a 1-d sequence")
    return values


def seasonal_naive_point(
    history,
    horizon: int,
    season_length: int = 52,
) -> np.ndarray:
    """Repeat the last observed seasonal cycle.

    Falls back to a shorter season, then to last-value naive, when the
    history is shorter than ``season_length``.
    """
    history = _as_float_array(history)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if history.size == 0:
        return np.zeros(horizon, dtype=float)

    period = season_length
    if history.size < period:
        period = 4 if history.size >= 4 else 1

    forecasts = np.empty(horizon, dtype=float)
    for h in range(horizon):
        idx = history.size - period + (h % period)
        if idx < 0:
            forecasts[h] = history[-1]
        else:
            forecasts[h] = history[idx]
    return np.clip(forecasts, 0.0, None)


def moving_average_point(history, horizon: int, window: int = 4) -> np.ndarray:
    """Flat forecast equal to the mean of the last ``window`` observations."""
    history = _as_float_array(history)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if window <= 0:
        raise ValueError("window must be positive")
    if history.size == 0:
        return np.zeros(horizon, dtype=float)
    width = min(window, history.size)
    level = float(np.mean(history[-width:]))
    return np.full(horizon, max(level, 0.0), dtype=float)


def _in_sample_residuals(history: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """One-step residuals of a baseline on the training history."""
    min_train = 8 if method == "seasonal_naive" else 4
    residuals = []
    for t in range(min_train, history.size):
        train = history[:t]
        if method == "seasonal_naive":
            pred = seasonal_naive_point(train, 1, kwargs.get("season_length", 52))[0]
        elif method == "moving_average":
            pred = moving_average_point(train, 1, kwargs.get("window", 4))[0]
        else:
            raise ValueError(f"Unknown baseline method: {method}")
        residuals.append(history[t] - pred)
    if not residuals:
        return np.array([0.0])
    return np.asarray(residuals, dtype=float)


def residual_quantile_forecast(
    history,
    horizon: int,
    method: str,
    quantiles=DEFAULT_QUANTILES,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Point forecast plus residual-based quantile bands, clipped at zero."""
    history = _as_float_array(history)
    if method == "seasonal_naive":
        point = seasonal_naive_point(
            history, horizon, season_length=kwargs.get("season_length", 52)
        )
    elif method == "moving_average":
        point = moving_average_point(
            history, horizon, window=kwargs.get("window", 4)
        )
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    residuals = _in_sample_residuals(history, method, **kwargs)
    result = {"mean": point.copy(), "p50": point.copy()}
    for q in quantiles:
        adj = float(np.quantile(residuals, q))
        result[f"p{int(round(q * 100))}"] = np.clip(point + adj, 0.0, None)
    # Keep the median aligned with the point forecast for scoring stability.
    result["p50"] = point.copy()
    return result


def forecast_baselines_for_series(
    history,
    horizon: int,
    season_length: int = 52,
    window: int = 4,
) -> dict[str, dict[str, np.ndarray]]:
    return {
        "seasonal_naive": residual_quantile_forecast(
            history, horizon, "seasonal_naive", season_length=season_length
        ),
        "moving_average": residual_quantile_forecast(
            history, horizon, "moving_average", window=window
        ),
    }


def baseline_forecast_frame(
    features: pd.DataFrame,
    origin_date,
    horizon: int,
    method: str,
    season_length: int = 52,
    window: int = 4,
) -> pd.DataFrame:
    """Build a forecast frame for every series using only data up to origin."""
    origin_date = pd.to_datetime(origin_date)
    rows = []
    for series_id, group in features.groupby("series_id"):
        group = group.sort_values("date")
        history = group.loc[group["date"] <= origin_date, "units_sold"].to_numpy()
        future = group.loc[group["date"] > origin_date].head(horizon)
        if len(future) < horizon:
            continue
        preds = residual_quantile_forecast(
            history,
            horizon,
            method,
            season_length=season_length,
            window=window,
        )
        for i, (_, row) in enumerate(future.iterrows()):
            rows.append(
                {
                    "item_id": series_id,
                    "series_id": series_id,
                    "date": row["date"],
                    "actual": float(row["units_sold"]),
                    "mean_prediction": float(preds["mean"][i]),
                    "p10": float(preds["p10"][i]),
                    "p50": float(preds["p50"][i]),
                    "p90": float(preds["p90"][i]),
                    "method": method,
                    "origin_date": origin_date,
                }
            )
    return pd.DataFrame(rows)
