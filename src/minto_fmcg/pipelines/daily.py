"""Notebook-derived pipelines/daily; edit the notebook first, then re-export."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from minto_fmcg.decisions import allocate_production, build_decisions
from minto_fmcg.forecasting import FEATURES, horizon_bucket, make_snapshot
from minto_fmcg.monitoring.drift import feature_drift
from minto_fmcg.monitoring.performance import score_previous_forecast
from minto_fmcg.reporting.departments import write_department_report
from minto_fmcg.serving.model import verify_model
from minto_fmcg.utils.artifacts import file_digest, verify_daily_snapshot


def run_daily(root, input_path, as_of, output_root=None, mode="historical_replay"):
    root = Path(root).resolve()
    input_path = Path(input_path).resolve()
    as_of = pd.Timestamp(as_of).normalize()
    output_root = Path(output_root).resolve() if output_root else root / "artifacts/daily"
    if mode != "historical_replay":
        raise ValueError(
            "Current research model is authorized only for historical replay; company shadow/live release requires a separate qualification"
        )
    manifest = json.loads((root / "artifacts/models/current.json").read_text())
    scenario = json.loads((root / "configs/operations_scenario.json").read_text())
    policy = json.loads((root / "reports/experiments/policy_calibration.json").read_text())
    reference = json.loads(
        (root / "artifacts/models" / manifest["run_id"] / "feature_reference.json").read_text()
    )
    if (
        policy["model_run_id"] != manifest["run_id"]
        or reference["model_run_id"] != manifest["run_id"]
    ):
        raise ValueError("Policy/monitoring reference belongs to another model")
    age = (as_of - pd.Timestamp(manifest["trained_through"])).days
    if age < 0:
        raise ValueError("Cannot forecast an origin before model training cutoff")
    if age > 45:
        raise ValueError(
            "Model exceeds the 45-day research serving age limit; retraining review required"
        )
    start = time.perf_counter()
    model = verify_model(root, manifest)
    source_digest = file_digest(input_path)
    data = pd.read_parquet(input_path)
    if file_digest(input_path) != source_digest:
        raise ValueError("Input changed during reading; retry from a stable snapshot")
    if not pd.api.types.is_datetime64_any_dtype(data.Date):
        data["Date"] = pd.to_datetime(data.Date, errors="raise")
    history = data.loc[data.Date.le(as_of)].copy()
    if history.empty or history.Date.max() != as_of:
        raise ValueError("Input does not reach the requested business date")
    if history.duplicated(["Store_ID", "Product_ID", "Date"]).any():
        raise ValueError("Duplicate daily source keys")
    if not history.provenance_mode.eq("synthetic").all() or not history.currency.eq("USD").all():
        raise ValueError("Research model requires the declared synthetic USD source domain")
    numeric = [
        "Actual_Sales_Units",
        "Opening_Inventory_Units",
        "Closing_Inventory_Units",
        "Units_Wasted",
        "Received_Inventory_Units",
    ]
    if (
        history[numeric].isna().any().any()
        or not np.isfinite(history[numeric].to_numpy()).all()
        or history[numeric].lt(0).any().any()
    ):
        raise ValueError("Invalid operational quantity")
    if not history.Closing_Inventory_Units.eq(
        history.Opening_Inventory_Units - history.Actual_Sales_Units - history.Units_Wasted
    ).all():
        raise ValueError("Stock balance reconciliation failed")
    history = history.sort_values(["Store_ID", "Product_ID", "Date"])
    prior = history.groupby(["Store_ID", "Product_ID"]).Closing_Inventory_Units.shift()
    if (
        prior.notna()
        & ~history.Opening_Inventory_Units.eq(prior + history.Received_Inventory_Units)
    ).any():
        raise ValueError("Stock continuity failed")
    import ast

    notebook = json.loads((root / "notebooks/05_daily_operating_workflow.ipynb").read_text())
    definitions = [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in notebook["cells"]
        if "export" in c.get("metadata", {}).get("tags", [])
    ]
    operating_logic = hashlib.sha256(
        ast.dump(ast.parse("\n\n".join(definitions))).encode()
    ).hexdigest()
    identity = {
        "operating_logic_sha256": operating_logic,
        "model_files": manifest["files"],
        "as_of": str(as_of.date()),
        "input_sha256": source_digest,
        "model_run_id": manifest["run_id"],
        "scenario": scenario,
        "policy": policy,
        "feature_reference": reference,
        "mode": mode,
        "code_digests": {
            str(path.relative_to(root / "src")): file_digest(path)
            for path in sorted((root / "src/minto_fmcg").rglob("*.py"))
        },
    }
    run_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    destination = output_root / str(as_of.date()) / run_key
    if destination.exists():
        previous = verify_daily_snapshot(destination)
        return {
            "status": "verified_existing",
            "path": str(destination),
            "run_key": run_key,
            "mlflow_run_id": previous["mlflow_run_id"],
        }
    features = make_snapshot(history, as_of)
    if not set(features.Product_ID).issubset(reference["products"]) or not set(
        features.Store_ID
    ).issubset(reference["stores"]):
        raise ValueError("Unseen product/store requires cold-start qualification")
    forecasts = features[
        ["Store_ID", "Product_ID", "Category", "origin", "target_date", "horizon"]
    ].copy()
    forecasts["prediction"] = np.maximum(0, model.predict(features[FEATURES]))
    radius = np.array(
        [manifest["calibration"][bucket] for bucket in horizon_bucket(forecasts.horizon)]
    )
    forecasts["lower_80"] = np.maximum(0, forecasts.prediction - radius)
    forecasts["upper_80"] = forecasts.prediction + radius
    decisions = build_decisions(history, forecasts, as_of, scenario, policy["buffer_ratios"])
    production, solver = allocate_production(decisions, scenario)
    recent = history.loc[history.Date.gt(as_of - pd.Timedelta(days=28))].copy()
    recent["sold_cost"] = recent.Actual_Sales_Units * recent.Cost_Price_USD
    finance = (
        recent.groupby("Category")
        .agg(
            actual_revenue_28d_usd=("Sales_Revenue_USD", "sum"),
            actual_sold_cost_28d_usd=("sold_cost", "sum"),
            actual_waste_cost_28d_usd=("Waste_Financial_Loss_USD", "sum"),
        )
        .reset_index()
    )
    finance["gross_profit_before_waste_28d_usd"] = (
        finance.actual_revenue_28d_usd - finance.actual_sold_cost_28d_usd
    )
    finance = finance.merge(
        decisions.groupby("Category")
        .agg(
            inventory_value_usd=("inventory_value_usd", "sum"),
            proposed_purchase_outlay_usd=("proposed_purchase_outlay_usd", "sum"),
            full_price_gross_margin_7d_usd=("full_price_gross_margin_7d_usd", "sum"),
        )
        .reset_index(),
        on="Category",
        validate="one_to_one",
    )
    drift = feature_drift(features, reference)
    monitoring = {
        "mode": mode,
        "as_of": str(as_of.date()),
        "model_age_days": age,
        "wall_clock_data_age_days": (pd.Timestamp.now(tz="UTC").date() - as_of.date()).days,
        "feature_drift": drift,
        "drift_review_features": [k for k, v in drift.items() if v["psi"] > 0.2],
        "model_retraining_review_due": age >= 28,
        "data_balance_checks_passed": True,
        "previous_forecast_performance": score_previous_forecast(output_root, history, as_of),
    }
    management = {
        "as_of": str(as_of.date()),
        "mode": mode,
        "active_product_locations": len(decisions),
        "forecast_rows": len(forecasts),
        "predicted_sold_units_7d": float(
            forecasts.loc[forecasts.horizon.le(7), "prediction"].sum()
        ),
        "inventory_value_usd": float(decisions.inventory_value_usd.sum()),
        "proposed_purchase_outlay_usd": float(decisions.proposed_purchase_outlay_usd.sum()),
        "urgent_reviews": int(decisions.priority.eq("urgent_review").sum()),
        "production_unmet_units_scenario": int(production.unmet_units.sum())
        if len(production)
        else 0,
        "model_family": manifest["family"],
        "model_run_id": manifest["run_id"],
        "execution_enabled": False,
    }
    queue = decisions.loc[
        ~decisions.priority.eq("monitor"),
        ["Store_ID", "Product_ID", "Product_Name", "priority", "proposed_order_units"],
    ].copy()
    queue["review_id"] = [
        hashlib.sha256(f"{run_key}:{store}:{product}".encode()).hexdigest()[:16]
        for store, product in zip(queue.Store_ID, queue.Product_ID)
    ]
    queue["owner_department"] = "inventory_planning"
    queue["status"] = "open_scenario_review"
    queue["reason"] = "forecast_cover_and_replenishment_gap"
    output_root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlruns/mlflow.db'}")
    client = mlflow.MlflowClient()
    name = "minto-daily-operations"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            name, artifact_location=(root / "mlruns/artifacts" / name).as_uri()
        )
    )
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=f"daily_{as_of.date()}_{run_key[:6]}"
    ) as run:
        with tempfile.TemporaryDirectory(prefix=".daily-", dir=output_root) as temp:
            staged = Path(temp) / "payload"
            staged.mkdir()
            forecasts.to_parquet(staged / "forecasts.parquet", index=False)
            decisions.to_csv(staged / "operations.csv", index=False)
            finance.to_csv(staged / "finance.csv", index=False)
            production.to_csv(staged / "production_scenario.csv", index=False)
            queue.to_csv(staged / "review_queue.csv", index=False)
            for name, value in [
                ("management", management),
                ("monitoring", monitoring),
                ("scenario", scenario),
                ("production_solver", solver),
            ]:
                (staged / f"{name}.json").write_text(
                    json.dumps(value, indent=2, allow_nan=False) + "\n"
                )
            write_department_report(
                staged / "department_report.html",
                forecasts,
                decisions,
                finance,
                production,
                management,
                monitoring,
            )
            mlflow.set_tags(
                {
                    "mode": mode,
                    "model_run_id": manifest["run_id"],
                    "as_of": str(as_of.date()),
                    "run_key": run_key,
                }
            )
            mlflow.log_params(
                {
                    "input_sha256": source_digest,
                    "model_family": manifest["family"],
                    "model_age_days": age,
                }
            )
            mlflow.log_metrics(
                {
                    "forecast_rows": len(forecasts),
                    "urgent_reviews": management["urgent_reviews"],
                    "duration_seconds": time.perf_counter() - start,
                    "drift_flag_count": len(monitoring["drift_review_features"]),
                }
            )
            mlflow.log_dict(management, "management.json")
            mlflow.log_dict(monitoring, "monitoring.json")
            mlflow.log_dict(identity, "lineage.json")
            files = [
                {"path": p.name, "sha256": file_digest(p)}
                for p in sorted(staged.iterdir())
                if p.is_file()
            ]
            publication = {
                "run_key": run_key,
                "as_of": str(as_of.date()),
                "mlflow_run_id": run.info.run_id,
                "model_run_id": manifest["run_id"],
                "mode": mode,
                "files": files,
                "input_sha256": source_digest,
                "input_path": str(input_path.relative_to(root))
                if input_path.is_relative_to(root)
                else None,
            }
            (staged / "manifest.json").write_text(json.dumps(publication, indent=2) + "\n")
            verify_daily_snapshot(staged)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(destination)
        pointer_file = output_root / "latest.json"
        current = json.loads(pointer_file.read_text()) if pointer_file.exists() else None
        if current is None or pd.Timestamp(current["as_of"]) <= as_of:
            pointer = {**publication, "relative_path": str(destination.relative_to(output_root))}
            with tempfile.NamedTemporaryFile(
                mode="w", dir=output_root, prefix=".pointer-", delete=False
            ) as stream:
                json.dump(pointer, stream, indent=2)
                temporary_pointer = Path(stream.name)
            temporary_pointer.replace(pointer_file)
    return {
        "status": "published",
        "path": str(destination),
        "run_key": run_key,
        "mlflow_run_id": publication["mlflow_run_id"],
    }
