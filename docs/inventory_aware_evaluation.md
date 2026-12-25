# Inventory-aware forecasting evaluation

This note documents the leakage fix and the rolling-origin comparison added to follow the inventory-aware benchmarking principles in Alsaif (2026), [A systematic benchmarking pipeline for demand forecasting and inventory-aware supply chain decision support](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1936360/full).

## Source recommendation

The paper argues that demand-forecasting benchmarks should:

1. Prevent feature leakage by fitting lag / rolling statistics on past data only.
2. Compare models under a time-ordered protocol rather than a single optimistic split.
3. Report simple baselines alongside the candidate model.
4. Score forecasts with both accuracy metrics and inventory cost, because ranking by RMSE/WAPE can disagree with ranking by holding and shortage cost.

## Verified gap in this repository

Inspection of `src/forecasting.py`, `src/evaluation.py`, and `src/main.py` confirmed:

- `get_feature_configuration` placed `units_sold_lag_1`, `units_sold_lag_4`, `units_sold_lag_12`, rolling-window sales features, `stockout_flag`, and `temp_index` into GluonTS `feat_dynamic_real`.
- GluonTS treats `feat_dynamic_real` as a **known future** covariate covering the forecast horizon.
- `train_model_forecasting` built `test_ds` from the full series, so `make_evaluation_predictions` consumed those horizon covariates.
- For a 4-week horizon, week-1 `units_sold_lag_1` is known at the origin, but weeks 2–4 lags and windows are computed from sales that have not happened yet. `stockout_flag` on the horizon is an outcome, not a plan.
- `src/main.py` had training, tuning, and forecast export commented out, and there was no seasonal-naive or moving-average baseline.

A direct check on the old configuration showed that mutating future sales / stockouts changed the horizon covariate tensor.

GluonTS 0.16 DeepAR does not expose `past_feat_dynamic_real`. Past-only fields therefore cannot be passed as known-future covariates. Historical sales remain available through DeepAR's target context and internal lags.

## What changed

- Default `feat_dynamic_real` columns are now only origin-known covariates: planned price / promo fields, holiday flag, and calendar encodings.
- Sales lags, rolling windows, `stockout_flag`, and `temp_index` are classified as past-only and excluded from `feat_dynamic_real`.
- `src/evaluation.py` reuses the same feature configuration.
- Seasonal-naive and 4-week moving-average baselines were added, with residual-based p10/p50/p90 bands.
- A rolling-origin backtest reports WAPE, mean pinball loss at {0.1, 0.5, 0.9}, and realized inventory cost.
- Inventory cost uses the repository MILP to plan orders from the forecast, then replays those orders against **actual** demand with the existing purchase, holding, spoilage, and stockout terms.
- `src/main.py` trains, exports forecasts, and optimizes again when raw data are present.
- `pulp` was added as a declared dependency because the MILP already imported it.

## How to reproduce

```bash
uv sync --all-extras
uv run pytest
uv run python src/run_comparison.py
```

If `data/raw`, `data/processed`, or `data/features` are present, the comparison uses those files. Otherwise it builds a labeled synthetic weekly panel and writes `outputs/comparison_results.json`.

## Measured comparison

**Real-data metrics were not run.** The repository does not commit `data/`, and no real CSVs were available in this workspace. The numbers below are from the synthetic panel only (`n_stores=2`, `n_skus=2`, `n_weeks=80`, horizon 4, 3 rolling origins, DeepAR 8 epochs). They must not be read as results on the original retail extract.

| Method | WAPE | Pinball loss | Realized inventory cost |
|---|---:|---:|---:|
| DeepAR, leaky covariates | 0.194 | 1.662 | 1466.74 |
| DeepAR, fixed covariates | 0.203 | 1.735 | 1581.32 |
| Moving average | 0.189 | 1.296 | 1492.81 |
| Seasonal naive | 0.210 | 1.470 | 1431.39 |

On this synthetic panel the leaky DeepAR looks slightly more accurate than the fixed model, which is the expected direction if horizon sales / stockout covariates leak. Inventory cost does not follow WAPE exactly: seasonal naive has the lowest realized cost, and leaky DeepAR has much higher stockout cost than the fixed model (126.90 vs 27.00). That is the inventory-aware ranking the paper asks for.

## Limitations

- No real `data/` files were available, so the production DeepAR pipeline was not scored on the original dataset.
- The comparison DeepAR is a small CPU model (1 layer, hidden size 16, 8 epochs) used only to make the leaky-vs-fixed contrast runnable.
- DeepAR torch cannot ingest past-only dynamic covariates; those signals are omitted rather than recursively imputed over the horizon.
- `temp_index` is treated as unknown at the origin because the repository does not document it as a planned or published forecast.
- The MILP still defaults to the mean forecast and a 50% safety-stock rule; realized cost is computed afterwards from actual demand. Configurable newsvendor / quantile planning demand is documented in `docs/newsvendor_planning_demand.md`.
- Synthetic demand is a stand-in for missing retail data, not a substitute for a real backtest.
