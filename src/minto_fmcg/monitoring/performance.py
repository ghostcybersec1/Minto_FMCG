"""Notebook-derived monitoring/performance; edit the notebook first, then re-export."""

import json

import pandas as pd

from minto_fmcg.utils.artifacts import verify_daily_snapshot


def score_previous_forecast(output_root, history, as_of):
    candidates = []
    for manifest_file in output_root.glob("*/*/manifest.json"):
        record = json.loads(manifest_file.read_text())
        if pd.Timestamp(record["as_of"]) < as_of:
            candidates.append(
                (
                    pd.Timestamp(record["as_of"]),
                    manifest_file.stat().st_mtime_ns,
                    manifest_file,
                    record,
                )
            )
    if not candidates:
        return {"status": "no_prior_run", "observed_rows": 0}
    _, _, manifest_file, pointer = max(
        candidates, key=lambda candidate: (candidate[0], candidate[1])
    )
    previous = manifest_file.parent.resolve()
    if not previous.is_relative_to(output_root.resolve()):
        raise ValueError("Invalid prior-run path")
    verify_daily_snapshot(previous)
    forecast = pd.read_parquet(previous / "forecasts.parquet")
    forecast = forecast.loc[pd.to_datetime(forecast.target_date).le(as_of)]
    actual = history[["Store_ID", "Product_ID", "Date", "Actual_Sales_Units"]].rename(
        columns={"Date": "target_date"}
    )
    joined = forecast.merge(
        actual, on=["Store_ID", "Product_ID", "target_date"], validate="one_to_one"
    )
    if joined.empty:
        return {
            "status": "awaiting_actuals",
            "observed_rows": 0,
            "previous_run": pointer["run_key"],
        }
    error = joined.prediction - joined.Actual_Sales_Units
    denominator = float(joined.Actual_Sales_Units.sum())
    return {
        "status": "scored",
        "previous_run": pointer["run_key"],
        "observed_rows": len(joined),
        "mae": float(error.abs().mean()),
        "wape": float(error.abs().sum() / denominator) if denominator else None,
        "bias": float(error.sum() / denominator) if denominator else None,
        "coverage_80": float(
            (
                (joined.Actual_Sales_Units >= joined.lower_80)
                & (joined.Actual_Sales_Units <= joined.upper_80)
            ).mean()
        ),
    }
