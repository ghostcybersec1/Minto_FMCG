"""Batch orchestration extracted after successful 05_daily_operating_workflow.ipynb execution.

Edit the notebook and re-extract; core feature/model/decision definitions are shared.
"""

from minto_fmcg.pipelines.daily import run_daily


def run_operating_workflow(root):
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display

    ROOT = Path(root).resolve()
    PROCESSED = ROOT / "data/processed"
    REPORTS = ROOT / "reports"
    FIGURES = REPORTS / "figures"
    for directory in [PROCESSED, REPORTS, FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.max_columns", 24)
    plt.style.use("seaborn-v0_8-whitegrid")

    from minto_fmcg.forecasting import make_training

    MODEL = json.loads((ROOT / "artifacts/models/current.json").read_text())
    OPS = pd.read_parquet(PROCESSED / "supermarket_daily.parquet")
    reference_training = make_training(OPS, MODEL["trained_through"])
    reference = {
        "model_run_id": MODEL["run_id"],
        "trained_through": MODEL["trained_through"],
        "features": {},
    }
    for column in [
        "mean_7",
        "mean_28",
        "sd_28",
        "zero_rate_28",
        "stockout_rate_28",
        "last_closing_stock",
    ]:
        values = reference_training[column].to_numpy(dtype=float)
        cuts = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9))).tolist()
        counts = np.histogram(values, bins=[-np.inf, *cuts, np.inf])[0]
        reference["features"][column] = {
            "cuts": cuts,
            "proportions": (counts / counts.sum()).tolist(),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    reference["products"] = sorted(reference_training.Product_ID.unique().tolist())
    reference["stores"] = sorted(reference_training.Store_ID.unique().tolist())
    (ROOT / "artifacts/models" / MODEL["run_id"] / "feature_reference.json").write_text(
        json.dumps(reference, indent=2) + "\n"
    )
    print("Stored training-only drift reference for model", MODEL["run_id"])
    first = run_daily(ROOT, PROCESSED / "supermarket_daily.parquet", "2025-09-06")
    second = run_daily(ROOT, PROCESSED / "supermarket_daily.parquet", "2025-09-07")
    repeated = run_daily(ROOT, PROCESSED / "supermarket_daily.parquet", "2025-09-07")
    assert repeated["status"] == "verified_existing"
    assert (
        repeated["run_key"] == second["run_key"]
        and repeated["mlflow_run_id"] == second["mlflow_run_id"]
    )
    latest_path = Path(second["path"])
    monitoring = json.loads((latest_path / "monitoring.json").read_text())
    management = json.loads((latest_path / "management.json").read_text())
    assert monitoring["previous_forecast_performance"]["observed_rows"] == 400
    assert management["forecast_rows"] == 11200
    assert management["execution_enabled"] is False
    display(pd.Series(management).to_frame("daily_management"))
    display(pd.DataFrame(monitoring["feature_drift"]).T)
    print("Previous forecast scoring:", monitoring["previous_forecast_performance"])
    print("Repeat verified:", repeated)
    print("Department report:", latest_path / "department_report.html")
    summary = {
        "first_day": first,
        "latest_day": second,
        "idempotent_repeat": repeated,
        "management": management,
        "monitoring": monitoring,
        "notebook_first": True,
    }
    (REPORTS / "daily_workflow_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    import argparse
    import os
    from pathlib import Path

    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(
        description="Reproduce 05_daily_operating_workflow.ipynb as a batch pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        run_operating_workflow(args.root)
    except Exception:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    main()
