# Newsvendor planning demand for the inventory MILP

This note documents a follow-on to the inventory-aware evaluation harness. The source idea is the single-echelon / newsvendor treatment in the Stockpyl tutorial: [Single-Echelon Inventory Optimization](https://stockpyl.readthedocs.io/en/latest/tutorial/tutorial_seio.html). The newsvendor critical ratio `Cu / (Cu + Co)` is the demand quantile a single-period stockist should cover, given the cost of running short versus holding too much.

## Gap

`src/optimization.py` plans the MILP against `mean_prediction`. On the owner's real-data run of the previous evaluation harness, stockout cost was about 83% of total inventory cost for every method. Planning only to the mean leaves the expensive tail of demand uncovered.

The multi-period MILP with lead times, MOQ, case packs, capacity, and a leftover-inventory floor is not a textbook newsvendor. Using the critical-ratio quantile as the planning demand is therefore a heuristic.

## Stockout penalty actually in force

`src/optimization.py` contains three stockout expressions:

| Location | Expression | Used by the optimizer objective? | Used by realized cost? |
|---|---|---|---|
| `InventoryOptimizer._prepare_data` | `sell_price * 0.5` | No. The column is written and never read. | No |
| `InventoryOptimizer.optimize_store` | `sell_price * 1.5` if price > 0, else `unit_cost * 2` | Yes | Yes, via the same rule |
| Streamlit cost breakdown | `sell_price * 1.5` if price > 0, else `unit_cost * 2` | Dashboard only | Matches realized cost |

The penalty in force is **`1.5 × sell_price`**, or **`2 × unit_cost`** when the sell price is missing or non-positive. The unused `0.5 × sell_price` column is not the cost the MILP or the backtest charges.

## Safety stock and capacity

The MILP requires ending inventory `inv[t] >= 0.5 * planning_forecast` and, separately, `sum_i inv[i,t] <= capacity`.

Measured on a one-SKU toy with mean demand 10 and unlimited capacity:

- The default mean plan orders 15 in week 1 and leaves 5 units, exactly `0.5 * mean`.
- Capacity constrains **leftover** inventory, not weekly throughput. Capacity 5 with a safety floor of 5 is feasible. Capacity 4 is infeasible because the leftover floor and the capacity cap cannot both hold.
- Two SKUs with mean 10 each, safety 5 each, and capacity 12 remain feasible: leftover 5+5=10 fits, even though weekly demand is 20.

If a higher quantile were written into `mean_prediction` and the existing safety rule were left unchanged, both the demand target **and** the 50% leftover floor would rise. On the same toy, p90 = 16 would then order 24 (`16 + 0.5*16`) instead of the mean plan's 15. That counts the uncertainty buffer twice.

Quantile planning modes therefore:

- set MILP demand to the selected quantile, interpolated from p10/p50/p90;
- keep the leftover floor at `0.5 * mean_prediction`.

Default `planning_demand=mean` is unchanged: demand is the mean and the leftover floor is `0.5 * mean`.

## What changed

- `InventoryOptimizer(..., planning_demand="mean")` accepts `mean`, `critical_ratio`, `p75`, and `p90`.
- Critical ratio uses the in-force stockout penalty as `Cu` and weekly holding plus spoilage as `Co`.
- The target quantile is piecewise-linear in the forecast band. Ratios above 0.9 are extrapolated with the p50-to-p90 slope rather than capped at p90.
- `config/main.yaml` keeps `optimization.planning_demand: mean`.
- The rolling-origin comparison can rescore the same forecasts under each planning mode.

Stockpyl is not required. The critical ratio is a closed-form calculation.

## How to reproduce

```bash
uv sync --all-extras
uv run pytest
uv run python src/run_comparison.py --planning-demand-comparison
```

If `data/` is empty, the script uses the labeled synthetic panel and writes `outputs/planning_demand_comparison.json`. Those numbers are synthetic.

## Measured comparison

**Real-data metrics were not run.** `data/features/features.csv` was not present in this workspace. The numbers below are from the labeled synthetic panel only (`2` stores × `2` SKUs, `80` weeks, horizon `4`, `3` rolling origins, DeepAR `8` epochs). Forecasts are identical across planning modes; only the MILP demand target changes. Default `mean` costs match the previous synthetic evaluation.

| Method | Planning demand | Total cost | Stockout cost | Holding cost | Spoilage cost | Lost units |
|---|---|---:|---:|---:|---:|---:|
| DeepAR fixed | mean | 1581.32 | 27.00 | 244.40 | 32.59 | 2.00 |
| DeepAR fixed | critical ratio | 3017.36 | 0.00 | 581.20 | 77.49 | 0.00 |
| DeepAR fixed | p75 | 2344.87 | 0.00 | 429.00 | 57.20 | 0.00 |
| DeepAR fixed | p90 | 2883.80 | 0.00 | 551.00 | 73.47 | 0.00 |
| DeepAR leaky | mean | 1466.74 | 126.90 | 205.15 | 27.35 | 10.00 |
| DeepAR leaky | critical ratio | 2721.71 | 0.00 | 516.80 | 68.91 | 0.00 |
| DeepAR leaky | p75 | 2094.75 | 0.00 | 373.60 | 49.81 | 0.00 |
| DeepAR leaky | p90 | 2603.53 | 0.00 | 489.00 | 65.20 | 0.00 |
| Moving average | mean | 1492.81 | 18.00 | 228.95 | 30.53 | 1.33 |
| Moving average | critical ratio | 2136.43 | 0.00 | 389.20 | 51.89 | 0.00 |
| Moving average | p75 | 1849.09 | 0.00 | 319.20 | 42.56 | 0.00 |
| Moving average | p90 | 2077.54 | 0.00 | 374.30 | 49.91 | 0.00 |
| Seasonal naive | mean | 1431.39 | 18.00 | 217.70 | 29.03 | 1.33 |
| Seasonal naive | critical ratio | 2069.87 | 0.00 | 374.00 | 49.87 | 0.00 |
| Seasonal naive | p75 | 1795.29 | 0.00 | 308.20 | 41.09 | 0.00 |
| Seasonal naive | p90 | 2013.46 | 0.00 | 360.70 | 48.09 | 0.00 |

On this synthetic panel, stockout cost is a small share of total cost under mean planning, unlike the owner's real-data report from the previous harness. Every quantile mode drives lost units and stockout cost to zero, and every quantile mode also raises purchase, holding, spoilage, and total cost. Mean planning remains the lowest-cost policy on these synthetic folds. That ranking is specific to this synthetic cost mix and must not be read as a real-data result.

The synthetic critical ratio is about `0.941`, so the critical-ratio plan sits slightly above interpolated p90 after p50-to-p90 extrapolation. That is why critical-ratio total cost is a bit higher than p90.

## Limitations

- Real `data/features/features.csv` was not present in this workspace, so the planning-demand comparison was not run on the original retail extract.
- The critical ratio is a single-period heuristic inside a multi-period MILP.
- Only p10/p50/p90 are available, so other quantiles are interpolated or, above p90, extrapolated.
- Capacity still applies to leftover inventory only; a higher planning quantile does not by itself tighten the capacity constraint unless the leftover floor is also raised.
- Synthetic demand and costs are a stand-in for missing retail data, not a substitute for a real backtest.
