"""Clearly labeled synthetic demand / inventory data for offline evaluation.

This generator is used only when the repository's real ``data/`` files are
absent. Metrics computed from it must never be presented as real-data results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_retail_panel(
    n_stores: int = 2,
    n_skus: int = 2,
    n_weeks: int = 80,
    start_date: str = "2023-01-02",
    seed: int = 24,
) -> pd.DataFrame:
    """Return a processed-like weekly panel with inventory cost fields."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_weeks, freq="W-MON")
    rows = []

    for store_idx in range(n_stores):
        store_id = f"S{store_idx + 1}"
        for sku_idx in range(n_skus):
            sku_id = f"SKU{sku_idx + 1}"
            series_id = f"{store_id}_{sku_id}"
            base = 18 + 6 * store_idx + 4 * sku_idx
            unit_cost = 4.0 + sku_idx
            sell_price = unit_cost * 1.8
            lead_time = 1
            on_hand = float(base * 3)

            for t, date in enumerate(dates):
                week_of_year = int(date.isocalendar().week)
                seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * week_of_year / 52.0)
                promo_flag = int((t + sku_idx) % 8 == 0)
                holiday_flag = int(week_of_year in {1, 51, 52})
                price_multiplier = 0.85 if promo_flag else 1.0
                demand_mean = base * seasonal * (1.35 if promo_flag else 1.0)
                demand_mean *= 1.15 if holiday_flag else 1.0
                unconstrained = max(rng.normal(demand_mean, 2.5), 0.0)

                # Weekly replenishment near mean demand, with occasional
                # shortfalls so stockout_flag is an outcome rather than a plan.
                receipt = max(demand_mean * (0.85 if t % 11 == 0 else 1.05), 0.0)
                available = on_hand + receipt
                units_sold = float(np.round(min(available, unconstrained)))
                stockout_flag = int(unconstrained - units_sold > 0.5)
                on_hand = max(available - units_sold, 0.0)

                rows.append(
                    {
                        "date": date,
                        "week_id": t,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "series_id": series_id,
                        "units_sold": units_sold,
                        "unconstrained_demand": float(unconstrained),
                        "sell_price": float(sell_price * price_multiplier),
                        "promo_flag": promo_flag,
                        "price_multiplier": price_multiplier,
                        "stockout_flag": stockout_flag,
                        "holiday_flag": holiday_flag,
                        "temp_index": float(10 + 8 * np.sin(2 * np.pi * t / 52.0)),
                        "supplier_id": sku_idx + 1,
                        "lead_time_weeks": lead_time,
                        "moq": 4,
                        "case_pack": 2,
                        "unit_cost": unit_cost,
                        "spoilage_rate_per_week": 0.02,
                        "max_weekly_supply_units": 80.0,
                        "holding_cost_per_unit_week": 0.15 * unit_cost,
                        "capacity_units": 500.0,
                        "on_hand_start": float(base * 2),
                        "month": int(date.month),
                        "season": "synthetic",
                        "region": "synthetic",
                        "category": f"cat{sku_idx + 1}",
                    }
                )

    df = pd.DataFrame(rows)
    df.attrs["data_source"] = "synthetic"
    df.attrs["label"] = (
        "SYNTHETIC demand/inventory panel; not the repository's real retail data"
    )
    return df
