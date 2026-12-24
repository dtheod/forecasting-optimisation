"""Forecast accuracy metrics used by the rolling-origin backtest."""

from __future__ import annotations

import numpy as np


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: sum |y - yhat| / sum |y|."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0 if np.sum(np.abs(y_pred)) == 0 else float("inf")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def pinball_loss(y_true, y_quantile, quantile: float) -> float:
    """Mean pinball / quantile loss at a single quantile level."""
    y_true = np.asarray(y_true, dtype=float)
    y_quantile = np.asarray(y_quantile, dtype=float)
    err = y_true - y_quantile
    loss = np.maximum(quantile * err, (quantile - 1.0) * err)
    return float(np.mean(loss))


def mean_pinball_loss(y_true, quantile_forecasts: dict[float, np.ndarray]) -> float:
    """Average pinball loss across the supplied quantile forecasts."""
    if not quantile_forecasts:
        raise ValueError("quantile_forecasts must not be empty")
    losses = [
        pinball_loss(y_true, preds, q) for q, preds in quantile_forecasts.items()
    ]
    return float(np.mean(losses))
