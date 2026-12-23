"""Notebook-derived features/build_features; edit the notebook first, then re-export."""

import numpy as np
import pandas as pd

from minto_fmcg.models.baselines import croston_sba

KEYS = ["Store_ID", "Product_ID"]

CATEGORICAL = ["Store_ID", "Product_ID", "Category"]

NUMERIC = [
    "horizon",
    "target_weekday",
    "target_weekend",
    "doy_sin",
    "doy_cos",
    "mean_7",
    "mean_14",
    "mean_28",
    "sd_28",
    "median_28",
    "max_28",
    "zero_rate_28",
    "stockout_rate_28",
    "promotion_rate_28",
    "last_sales",
    "last_closing_stock",
    "mean_receipts_28",
    "sales_trend_7_28",
    "seasonal_naive",
    "croston_sba",
    "Base_Price_USD",
    "Cost_Price_USD",
    "Is_Perishable",
    "Expiry_Applicable",
]

FEATURES = CATEGORICAL + NUMERIC


def make_snapshot(frame, origin, horizon=28):
    origin = pd.Timestamp(origin)
    history = frame.loc[frame.Date.le(origin)].sort_values(KEYS + ["Date"])
    if history.empty:
        raise ValueError("No history at forecast origin")
    if history.Date.max() != origin:
        raise ValueError("Latest observations do not reach origin")
    recent = history.loc[history.Date.gt(origin - pd.Timedelta(days=28))]
    counts = recent.groupby(KEYS).Date.nunique()
    if not counts.eq(28).all():
        raise ValueError("Each active series needs 28 observed calendar days")
    last = history.groupby(KEYS, sort=True).tail(1)
    stats = (
        recent.groupby(KEYS)
        .agg(
            mean_28=("Actual_Sales_Units", "mean"),
            sd_28=("Actual_Sales_Units", "std"),
            median_28=("Actual_Sales_Units", "median"),
            max_28=("Actual_Sales_Units", "max"),
            zero_rate_28=("Actual_Sales_Units", lambda s: s.eq(0).mean()),
            stockout_rate_28=("Out_Of_Stock_Flag", "mean"),
            promotion_rate_28=("Promotion_Active", "mean"),
            mean_receipts_28=("Received_Inventory_Units", "mean"),
        )
        .reset_index()
    )
    for days in [7, 14]:
        means = (
            history.loc[history.Date.gt(origin - pd.Timedelta(days=days))]
            .groupby(KEYS)
            .Actual_Sales_Units.mean()
            .rename(f"mean_{days}")
        )
        stats = stats.merge(means, on=KEYS, validate="one_to_one")
    sparse = (
        history.loc[history.Date.gt(origin - pd.Timedelta(days=90))]
        .groupby(KEYS)
        .Actual_Sales_Units.apply(lambda s: croston_sba(s.to_numpy()))
        .rename("croston_sba")
    )
    stats = stats.merge(sparse, on=KEYS, validate="one_to_one")
    attrs = last[
        KEYS
        + [
            "Category",
            "Base_Price_USD",
            "Cost_Price_USD",
            "Is_Perishable",
            "Expiry_Applicable",
            "Actual_Sales_Units",
            "Closing_Inventory_Units",
        ]
    ].rename(
        columns={
            "Actual_Sales_Units": "last_sales",
            "Closing_Inventory_Units": "last_closing_stock",
        }
    )
    stats = stats.merge(attrs, on=KEYS, validate="one_to_one")
    stats["sales_trend_7_28"] = (stats.mean_7 - stats.mean_28) / (stats.mean_28 + 1)
    future = pd.DataFrame({"horizon": np.arange(1, horizon + 1, dtype=int)})
    future["target_date"] = origin + pd.to_timedelta(future.horizon, unit="D")
    future["target_weekday"] = future.target_date.dt.dayofweek
    future["target_weekend"] = future.target_weekday.ge(5).astype(int)
    future["doy_sin"] = np.sin(2 * np.pi * future.target_date.dt.dayofyear / 365.25)
    future["doy_cos"] = np.cos(2 * np.pi * future.target_date.dt.dayofyear / 365.25)
    result = stats.merge(future, how="cross")
    week = history.loc[
        history.Date.gt(origin - pd.Timedelta(days=7)), KEYS + ["Date", "Actual_Sales_Units"]
    ].copy()
    week["target_weekday"] = week.Date.dt.dayofweek
    week = week.rename(columns={"Actual_Sales_Units": "seasonal_naive"})
    result = result.merge(
        week[KEYS + ["target_weekday", "seasonal_naive"]],
        on=KEYS + ["target_weekday"],
        validate="many_to_one",
    )
    result["origin"] = origin
    result = result.sort_values(KEYS + ["horizon"]).reset_index(drop=True)
    if result[FEATURES].isna().any().any():
        raise ValueError("Incomplete origin features")
    return result


def attach_labels(snapshot, frame, cutoff):
    labels = frame.loc[
        frame.Date.le(pd.Timestamp(cutoff)),
        KEYS + ["Date", "Actual_Sales_Units", "Out_Of_Stock_Flag"],
    ]
    labels = labels.rename(
        columns={
            "Date": "target_date",
            "Actual_Sales_Units": "y",
            "Out_Of_Stock_Flag": "target_stockout",
        }
    )
    return snapshot.merge(labels, on=KEYS + ["target_date"], validate="one_to_one")


def make_training(frame, cutoff, stride=14):
    cutoff = pd.Timestamp(cutoff)
    anchors = pd.date_range(
        frame.Date.min() + pd.Timedelta(days=27), cutoff - pd.Timedelta(days=1), freq=f"{stride}D"
    )
    parts = [attach_labels(make_snapshot(frame, anchor), frame, cutoff) for anchor in anchors]
    result = pd.concat(parts, ignore_index=True)
    assert (result.origin < result.target_date).all() and result.target_date.le(cutoff).all()
    return result
