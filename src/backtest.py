"""Rolling-origin backtest with accuracy and inventory-aware cost metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from baselines import baseline_forecast_frame
from inventory_scoring import score_forecast_inventory_cost
from metrics import mean_pinball_loss, wape
from planning_demand import PLANNING_DEMAND_MODES


def rolling_origins(dates, horizon: int, n_origins: int, min_history: int):
    """Return forecast-origin timestamps for an expanding-window backtest."""
    unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(dates).unique())))
    if horizon <= 0 or n_origins <= 0:
        raise ValueError("horizon and n_origins must be positive")
    last_origin_idx = len(unique_dates) - horizon - 1
    first_origin_idx = min_history - 1
    if last_origin_idx < first_origin_idx:
        raise ValueError("Not enough history for the requested rolling-origin setup")

    candidate_idxs = list(range(first_origin_idx, last_origin_idx + 1))
    if len(candidate_idxs) <= n_origins:
        chosen = candidate_idxs
    else:
        chosen = np.linspace(0, len(candidate_idxs) - 1, n_origins, dtype=int)
        chosen = [candidate_idxs[i] for i in chosen]
        # Preserve order and uniqueness after integer rounding.
        chosen = sorted(set(chosen))
    return [unique_dates[i] for i in chosen]


def score_forecast_frame(forecast_df: pd.DataFrame) -> dict[str, float]:
    y_true = forecast_df["actual"].to_numpy(dtype=float)
    point = forecast_df["p50"].to_numpy(dtype=float)
    quantiles = {
        0.1: forecast_df["p10"].to_numpy(dtype=float),
        0.5: forecast_df["p50"].to_numpy(dtype=float),
        0.9: forecast_df["p90"].to_numpy(dtype=float),
    }
    return {
        "wape": wape(y_true, point),
        "pinball_loss": mean_pinball_loss(y_true, quantiles),
    }


def evaluate_forecast_frame(
    forecast_df: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    planning_demand: str = "mean",
) -> dict[str, float]:
    metrics = score_forecast_frame(forecast_df)
    metrics.update(
        score_forecast_inventory_cost(
            forecast_df, features, horizon, planning_demand=planning_demand
        )
    )
    return metrics


def run_baseline_backtest(
    features: pd.DataFrame,
    horizon: int = 4,
    n_origins: int = 4,
    min_history: int = 26,
    methods=("seasonal_naive", "moving_average"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = rolling_origins(features["date"], horizon, n_origins, min_history)
    fold_rows = []
    forecast_frames = []
    for origin in origins:
        for method in methods:
            preds = baseline_forecast_frame(features, origin, horizon, method)
            if preds.empty:
                continue
            scored = evaluate_forecast_frame(preds, features, horizon)
            scored.update({"method": method, "origin_date": origin, "n_rows": len(preds)})
            fold_rows.append(scored)
            forecast_frames.append(preds)
    folds = pd.DataFrame(fold_rows)
    forecasts = (
        pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    )
    return folds, forecasts


def summarize_folds(folds: pd.DataFrame) -> pd.DataFrame:
    if folds.empty:
        return folds
    metric_cols = [
        c
        for c in [
            "wape",
            "pinball_loss",
            "total_inventory_cost",
            "holding_cost",
            "stockout_cost",
            "purchase_cost",
            "spoilage_cost",
            "lost_units",
        ]
        if c in folds.columns
    ]
    summary = (
        folds.groupby("method", as_index=False)[metric_cols]
        .mean()
        .sort_values("method")
        .reset_index(drop=True)
    )
    return summary


def score_forecasts_by_planning_demand(
    forecasts: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    planning_modes: tuple[str, ...] = PLANNING_DEMAND_MODES,
) -> pd.DataFrame:
    """Score the same origin forecasts under each MILP planning-demand mode."""
    if forecasts.empty:
        return pd.DataFrame()
    rows = []
    grouped = forecasts.groupby(["method", "origin_date"], sort=False)
    for (method, origin), group in grouped:
        accuracy = score_forecast_frame(group)
        for mode in planning_modes:
            scored = dict(accuracy)
            scored.update(
                score_forecast_inventory_cost(
                    group, features, horizon, planning_demand=mode
                )
            )
            scored.update(
                {
                    "method": method,
                    "origin_date": origin,
                    "planning_demand": mode,
                    "n_rows": len(group),
                }
            )
            rows.append(scored)
    return pd.DataFrame(rows)


def summarize_planning_folds(folds: pd.DataFrame) -> pd.DataFrame:
    if folds.empty:
        return folds
    metric_cols = [
        c
        for c in [
            "wape",
            "pinball_loss",
            "total_inventory_cost",
            "holding_cost",
            "stockout_cost",
            "purchase_cost",
            "spoilage_cost",
            "lost_units",
        ]
        if c in folds.columns
    ]
    return (
        folds.groupby(["method", "planning_demand"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["method", "planning_demand"])
        .reset_index(drop=True)
    )


def _deepar_forecast_frame(
    features: pd.DataFrame,
    origin_date,
    horizon: int,
    include_leaky_future_covariates: bool,
    epochs: int,
    context_length: int,
    seed: int,
) -> pd.DataFrame:
    """Train DeepAR on history up to origin and forecast the next horizon."""
    import torch
    from gluonts.evaluation import make_evaluation_predictions

    from forecasting import (
        build_listdataset,
        get_feature_configuration,
        train_model_forecasting,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    origin_date = pd.to_datetime(origin_date)
    df = features.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "supplier_id" in df.columns:
        if str(df["supplier_id"].dtype) == "category":
            df["supplier_id"] = df["supplier_id"].astype(str)
        df["supplier_id"] = pd.to_numeric(df["supplier_id"], errors="coerce").fillna(0).astype(int)

    history = df[df["date"] <= origin_date].copy()
    # Evaluation frame includes the horizon so GluonTS can score the last H
    # steps. Known-future covariates may cover those weeks; past-only fields
    # must not be placed in feat_dynamic_real.
    eval_end = origin_date + pd.Timedelta(weeks=horizon)
    eval_df = df[df["date"] <= eval_end].copy()

    config = OmegaConf.create(
        {
            "model": {
                "horizon": horizon,
                "context_length": context_length,
                "epochs": epochs,
                "num_layers": 1,
                "hidden_size": 16,
                "dropout": 0.1,
            }
        }
    )
    method_name = (
        "deepar_leaky" if include_leaky_future_covariates else "deepar_fixed"
    )
    model_dir = f"models/backtest_{method_name}"
    train_model_forecasting.fn(
        df=history,
        config=config,
        model_dir=model_dir,
        include_leaky_future_covariates=include_leaky_future_covariates,
    )

    from gluonts.model.predictor import Predictor
    from pathlib import Path

    predictor = Predictor.deserialize(Path(model_dir))
    (
        feat_dynamic_real_cols,
        feat_static_cat_cols,
        feat_static_real_cols,
        _cardinality,
    ) = get_feature_configuration.fn(
        eval_df, include_leaky_future_covariates=include_leaky_future_covariates
    )
    test_ds = build_listdataset.fn(
        eval_df,
        "units_sold",
        "date",
        "series_id",
        feat_dynamic_real_cols,
        feat_static_cat_cols,
        feat_static_real_cols,
        "W-MON",
    )
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=test_ds, predictor=predictor, num_samples=50
    )

    rows = []
    history_max = (
        history.groupby("series_id")["units_sold"].max().to_dict()
    )
    # Align to the Monday calendar used by the feature table. Pandas
    # W-MON Period.to_timestamp() defaults to the Tuesday week start and
    # would otherwise break the MILP date merge.
    future_dates = list(
        sorted(df.loc[df["date"] > origin_date, "date"].unique())[:horizon]
    )
    for forecast, ts in zip(forecast_it, ts_it):
        p10 = np.asarray(forecast.quantile(0.1), dtype=float)
        p50 = np.asarray(forecast.quantile(0.5), dtype=float)
        p90 = np.asarray(forecast.quantile(0.9), dtype=float)
        mean = np.asarray(forecast.mean, dtype=float)
        # Poorly scaled samples can explode the MILP. Cap at 3x the
        # origin-known historical max so inventory cost stays comparable.
        cap = max(float(history_max.get(forecast.item_id, 1.0)) * 3.0, 1.0)
        p10 = np.clip(p10, 0.0, cap)
        p50 = np.clip(p50, 0.0, cap)
        p90 = np.clip(p90, 0.0, cap)
        mean = np.clip(mean, 0.0, cap)
        series_actuals = (
            df.loc[df["series_id"] == forecast.item_id, ["date", "units_sold"]]
            .drop_duplicates("date")
            .set_index("date")["units_sold"]
        )
        for i, date in enumerate(future_dates):
            actual = float(series_actuals.loc[date]) if date in series_actuals.index else np.nan
            rows.append(
                {
                    "item_id": forecast.item_id,
                    "series_id": forecast.item_id,
                    "date": pd.to_datetime(date),
                    "actual": actual,
                    "mean_prediction": float(mean[i]),
                    "p10": float(p10[i]),
                    "p50": float(p50[i]),
                    "p90": float(p90[i]),
                    "method": method_name,
                    "origin_date": origin_date,
                }
            )
    return pd.DataFrame(rows)


def run_deepar_backtest(
    features: pd.DataFrame,
    horizon: int = 4,
    n_origins: int = 3,
    min_history: int = 26,
    include_leaky_future_covariates: bool = False,
    epochs: int = 8,
    context_length: int = 16,
    seed: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = rolling_origins(features["date"], horizon, n_origins, min_history)
    fold_rows = []
    forecast_frames = []
    method_name = (
        "deepar_leaky" if include_leaky_future_covariates else "deepar_fixed"
    )
    for i, origin in enumerate(origins):
        preds = _deepar_forecast_frame(
            features,
            origin,
            horizon,
            include_leaky_future_covariates=include_leaky_future_covariates,
            epochs=epochs,
            context_length=context_length,
            seed=seed + i,
        )
        scored = evaluate_forecast_frame(preds, features, horizon)
        scored.update({"method": method_name, "origin_date": origin, "n_rows": len(preds)})
        fold_rows.append(scored)
        forecast_frames.append(preds)
    folds = pd.DataFrame(fold_rows)
    forecasts = (
        pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame()
    )
    return folds, forecasts
