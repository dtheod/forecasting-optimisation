"""Reproducible leaky vs fixed vs baseline comparison.

Usage:
    uv run python src/run_comparison.py
    uv run python src/run_comparison.py --skip-deepar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from backtest import (  # noqa: E402
    run_baseline_backtest,
    run_deepar_backtest,
    score_forecasts_by_planning_demand,
    summarize_folds,
    summarize_planning_folds,
)
from planning_demand import PLANNING_DEMAND_MODES  # noqa: E402
from feature_engineering import prepare_data_for_training  # noqa: E402
from synthetic_data import generate_synthetic_retail_panel  # noqa: E402


def load_evaluation_frame(data_path: Path | None) -> tuple[pd.DataFrame, str]:
    processed_default = ROOT / "data" / "processed" / "processed_data.csv"
    features_default = ROOT / "data" / "features" / "features.csv"

    if data_path is not None and data_path.exists():
        df = pd.read_csv(data_path)
        source = f"user-supplied file {data_path}"
    elif features_default.exists():
        df = pd.read_csv(features_default)
        source = "real features from data/features/features.csv"
    elif processed_default.exists():
        df = pd.read_csv(processed_default)
        source = "real processed data from data/processed/processed_data.csv"
    else:
        df = generate_synthetic_retail_panel()
        source = "SYNTHETIC"

    df["date"] = pd.to_datetime(df["date"])
    needed_feature_cols = {
        "units_sold_lag_1",
        "month_sin",
        "series_id",
    }
    if not needed_feature_cols.issubset(df.columns):
        df = prepare_data_for_training.fn(df)
        df["date"] = pd.to_datetime(df["date"])
    return df, source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--n-origins", type=int, default=3)
    parser.add_argument("--min-history", type=int, default=26)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--skip-deepar", action="store_true")
    parser.add_argument(
        "--planning-demand-comparison",
        action="store_true",
        help=(
            "Reuse the same rolling-origin forecasts and rescore inventory "
            "cost under mean, critical_ratio, p75, and p90 planning demand."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "comparison_results.json",
    )
    parser.add_argument(
        "--planning-output",
        type=Path,
        default=ROOT / "outputs" / "planning_demand_comparison.json",
    )
    args = parser.parse_args()

    features, source = load_evaluation_frame(args.data_path)
    print(f"Data source: {source}")
    if source == "SYNTHETIC":
        print(
            "Real repository data was not available. "
            "All metrics below are from clearly labeled synthetic data."
        )

    baseline_folds, baseline_forecasts = run_baseline_backtest(
        features,
        horizon=args.horizon,
        n_origins=args.n_origins,
        min_history=args.min_history,
    )
    fold_tables = [baseline_folds]
    forecast_tables = [baseline_forecasts]

    if not args.skip_deepar:
        leaky_folds, leaky_forecasts = run_deepar_backtest(
            features,
            horizon=args.horizon,
            n_origins=args.n_origins,
            min_history=args.min_history,
            include_leaky_future_covariates=True,
            epochs=args.epochs,
        )
        fixed_folds, fixed_forecasts = run_deepar_backtest(
            features,
            horizon=args.horizon,
            n_origins=args.n_origins,
            min_history=args.min_history,
            include_leaky_future_covariates=False,
            epochs=args.epochs,
        )
        fold_tables.extend([leaky_folds, fixed_folds])
        forecast_tables.extend([leaky_forecasts, fixed_forecasts])

    folds = pd.concat(fold_tables, ignore_index=True)
    summary = summarize_folds(folds)
    print("\nPer-origin folds:")
    print(folds.to_string(index=False))
    print("\nMean metrics by method:")
    print(summary.to_string(index=False))

    payload = {
        "data_source": source,
        "real_data_metrics_run": source != "SYNTHETIC",
        "horizon": args.horizon,
        "n_origins": args.n_origins,
        "summary": summary.to_dict(orient="records"),
        "folds": folds.assign(
            origin_date=lambda d: d["origin_date"].astype(str)
        ).to_dict(orient="records"),
        "notes": [
            "WAPE and pinball loss are forecast-accuracy metrics.",
            "total_inventory_cost is realized cost after planning with the repository MILP.",
            "deepar_leaky uses the previous feat_dynamic_real list, including sales lags and stockout_flag on the horizon.",
            "deepar_fixed uses only covariates known at the forecast origin.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nWrote {args.output}")

    if args.planning_demand_comparison:
        forecasts = pd.concat(forecast_tables, ignore_index=True)
        planning_folds = score_forecasts_by_planning_demand(
            forecasts,
            features,
            args.horizon,
            planning_modes=PLANNING_DEMAND_MODES,
        )
        planning_summary = summarize_planning_folds(planning_folds)
        print("\nPlanning-demand comparison on the same forecasts:")
        print(planning_summary.to_string(index=False))
        planning_payload = {
            "data_source": source,
            "real_data_metrics_run": source != "SYNTHETIC",
            "horizon": args.horizon,
            "n_origins": args.n_origins,
            "planning_modes": list(PLANNING_DEMAND_MODES),
            "summary": planning_summary.to_dict(orient="records"),
            "folds": planning_folds.assign(
                origin_date=lambda d: d["origin_date"].astype(str)
            ).to_dict(orient="records"),
            "notes": [
                "Forecasts are identical across planning-demand modes; only the MILP demand target changes.",
                "Default mean planning keeps the historical 0.5 * mean safety-stock floor.",
                "Quantile modes plan on the selected demand quantile and keep the safety-stock floor at 0.5 * mean so the buffer is not counted twice.",
                "The newsvendor critical ratio is a heuristic inside this multi-period MILP, not an optimal base-stock policy.",
                "Stockout penalty in force is 1.5 * sell_price, or 2 * unit_cost when price is missing.",
            ],
        }
        args.planning_output.parent.mkdir(parents=True, exist_ok=True)
        args.planning_output.write_text(
            json.dumps(planning_payload, indent=2, default=str)
        )
        print(f"\nWrote {args.planning_output}")


if __name__ == "__main__":
    main()
