"""Batch orchestration extracted after successful 04_inventory_finance_and_capacity.ipynb execution.

Edit the notebook and re-extract; core feature/model/decision definitions are shared.
"""

from minto_fmcg.decision.inventory import build_decisions, replay_inventory
from minto_fmcg.decision.production import allocate_production


def run_policy(root):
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
    import mlflow
    import mlflow.sklearn

    from minto_fmcg.forecasting import (
        FEATURES,
        BaselineRegressor,
        attach_labels,
        build_model,
        make_snapshot,
        make_training,
    )

    OPS = pd.read_parquet(PROCESSED / "supermarket_daily.parquet")
    MODEL = json.loads((ROOT / "artifacts/models/current.json").read_text())
    PROTOCOL = json.loads((ROOT / "configs/modeling.json").read_text())
    SCENARIO = json.loads((ROOT / "configs/operations_scenario.json").read_text())
    AS_OF = pd.Timestamp(PROTOCOL["final_origin"])
    FORECASTS = pd.read_parquet(REPORTS / "experiments/predictions/final_forecasts.parquet")
    assert pd.Timestamp(MODEL["trained_through"]) == AS_OF
    assert FORECASTS.origin.eq(AS_OF).all()
    TRACK = ROOT / "mlruns"
    mlflow.set_tracking_uri(f"sqlite:///{TRACK / 'mlflow.db'}")
    client = mlflow.MlflowClient()
    name = "minto-operations-policy"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(name, artifact_location=(TRACK / "artifacts" / name).as_uri())
    )
    cal_origin = pd.Timestamp(PROTOCOL["calibration_origin"])
    training = make_training(OPS, cal_origin)
    validation = attach_labels(
        make_snapshot(OPS, cal_origin), OPS, cal_origin + pd.Timedelta(days=28)
    )
    model = build_model(MODEL["family"], MODEL["params"]).fit(training[FEATURES], training.y)
    validation["prediction"] = np.maximum(0, model.predict(validation[FEATURES]))
    buffer_ratios = {}
    for protection in range(2, 6):
        sums = (
            validation.loc[validation.horizon.le(protection)]
            .groupby(["Store_ID", "Product_ID"])[["y", "prediction"]]
            .sum()
        )
        residual_ratio = (sums.y - sums.prediction) / (sums.prediction + 1)
        buffer_ratios[str(protection)] = float(
            max(0, np.quantile(residual_ratio, SCENARIO["calibration_quantile"], method="higher"))
        )
    policy_calibration = {
        "model_run_id": MODEL["run_id"],
        "calibration_origin": str(cal_origin.date()),
        "target": "observed_sales",
        "quantile": SCENARIO["calibration_quantile"],
        "buffer_ratios": buffer_ratios,
        "scope": "empirical_scenario_not_service_guarantee",
    }
    (REPORTS / "experiments/policy_calibration.json").write_text(
        json.dumps(policy_calibration, indent=2) + "\n"
    )
    display(pd.Series(buffer_ratios).to_frame("cumulative_underprediction_buffer_ratio"))
    decisions = build_decisions(OPS, FORECASTS, AS_OF, SCENARIO, buffer_ratios)
    decisions.to_parquet(PROCESSED / "development_replenishment_proposals.parquet", index=False)
    finance = decisions.groupby("Category").agg(
        inventory_value_usd=("inventory_value_usd", "sum"),
        proposed_purchase_outlay_usd=("proposed_purchase_outlay_usd", "sum"),
        full_price_gross_margin_7d_usd=("full_price_gross_margin_7d_usd", "sum"),
        recent_waste_cost_usd=("waste_cost_28", "sum"),
        urgent_product_locations=("priority", lambda s: s.eq("urgent_review").sum()),
    )
    finance.to_csv(REPORTS / "department_finance_scenario_usd.csv")
    display(finance.round(2))
    display(
        decisions.sort_values(
            ["forecast_cover_days", "stockout_rate_28"], ascending=[True, False]
        ).head(15)[
            [
                "Store_ID",
                "Product_Name",
                "on_hand_units",
                "forecast_cover_days",
                "proposed_order_units",
                "proposed_purchase_outlay_usd",
                "priority",
            ]
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    finance.sort_values("proposed_purchase_outlay_usd").proposed_purchase_outlay_usd.plot.barh(
        ax=axes[0], color="#195f91"
    )
    axes[0].set_xlabel("Proposed procurement outlay (USD) · assumptions required")
    decisions.priority.value_counts().plot.bar(ax=axes[1], color="#c86432")
    axes[1].set_ylabel("Product-location review items")
    fig.tight_layout()
    fig.savefig(FIGURES / "replenishment_finance_scenario.png", dpi=160)
    plt.show()
    baseline_name = json.loads((REPORTS / "experiments/selection.json").read_text())[
        "best_baseline"
    ]
    base_features = make_snapshot(OPS, AS_OF)
    base_forecast = base_features[["Store_ID", "Product_ID", "horizon"]].copy()
    base_forecast["prediction"] = BaselineRegressor(baseline_name).predict(base_features[FEATURES])
    replays = []
    for policy, forecast in [
        ("baseline_fixed_buffer", base_forecast),
        ("ml_fixed_buffer", FORECASTS),
        ("ml_calibrated", FORECASTS),
    ]:
        replay = replay_inventory(OPS, forecast, AS_OF, SCENARIO, buffer_ratios, policy)
        replays.append(replay)
    replay = pd.concat(replays, ignore_index=True)
    replay.to_parquet(PROCESSED / "inventory_policy_replay.parquet", index=False)
    policy_summary = replay.groupby("policy").agg(
        demand_units=("demand_units", "sum"),
        sold_units=("sold_units", "sum"),
        lost_units=("lost_units", "sum"),
        wasted_units=("wasted_units", "sum"),
        holding_cost=("holding_cost", "sum"),
        waste_cost=("waste_cost", "sum"),
        order_cost=("order_cost", "sum"),
        lost_margin_opportunity=("lost_margin_opportunity", "sum"),
        purchase_outlay=("purchase_outlay", "sum"),
    )
    policy_summary["fill_rate"] = policy_summary.sold_units / policy_summary.demand_units
    policy_summary["modeled_total_cost"] = policy_summary[
        ["holding_cost", "waste_cost", "order_cost", "lost_margin_opportunity"]
    ].sum(axis=1)
    policy_summary["ending_inventory_value"] = (
        replay.loc[replay.date.eq(replay.date.max())]
        .groupby("policy")
        .closing_inventory_value.sum()
    )
    policy_summary.to_csv(REPORTS / "inventory_policy_comparison.csv")
    display(policy_summary.round(3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    policy_summary.fill_rate.plot.bar(ax=axes[0], ylim=(0, 1), color="#195f91")
    axes[0].set_ylabel("Unit fill rate in scenario")
    policy_summary[
        ["holding_cost", "waste_cost", "order_cost", "lost_margin_opportunity"]
    ].plot.bar(stacked=True, ax=axes[1])
    axes[1].set_ylabel("Modeled cost (USD)")
    fig.tight_layout()
    fig.savefig(FIGURES / "inventory_policy_comparison.png", dpi=160)
    plt.show()
    production, solver = allocate_production(decisions, SCENARIO)
    production.to_csv(REPORTS / "production_capacity_scenario.csv", index=False)
    capacity = production.groupby("Category")[
        [
            "required_units",
            "planned_units",
            "unmet_units",
            "capacity_minutes",
            "material_outlay_usd",
        ]
    ].sum()
    display(capacity.round(2))
    print(solver)
    assert capacity.capacity_minutes.le(
        SCENARIO["production"]["minutes_available_per_line"] + 1e-06
    ).all()
    assert (
        production.material_outlay_usd.sum()
        <= SCENARIO["production"]["material_spend_budget_usd"] + 1e-06
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    capacity[["planned_units", "unmet_units"]].plot.barh(stacked=True, ax=ax)
    ax.set_xlabel("Base units within each product · category totals for scenario reporting")
    fig.tight_layout()
    fig.savefig(FIGURES / "production_capacity_scenario.png", dpi=160)
    plt.show()
    with mlflow.start_run(
        experiment_id=experiment_id, run_name="inventory_and_capacity_scenarios"
    ) as run:
        mlflow.set_tags(
            {"model_run_id": MODEL["run_id"], "scope": "simulation_only", "currency": "USD"}
        )
        mlflow.log_dict(SCENARIO, "scenario_assumptions.json")
        mlflow.log_dict(policy_calibration, "policy_calibration.json")
        mlflow.log_dict(solver, "production_solver.json")
        for policy, row in policy_summary.iterrows():
            with mlflow.start_run(run_name=policy, nested=True):
                mlflow.log_metrics(row.to_dict())
        mlflow.log_metrics(
            {
                "proposed_purchase_outlay_usd": float(decisions.proposed_purchase_outlay_usd.sum()),
                "production_material_outlay_usd": float(production.material_outlay_usd.sum()),
                "unmet_production_units": float(production.unmet_units.sum()),
            }
        )
        for name in [
            "inventory_policy_comparison.csv",
            "production_capacity_scenario.csv",
            "department_finance_scenario_usd.csv",
        ]:
            mlflow.log_artifact(str(REPORTS / name), "department_reports")
        mlflow.log_artifact(
            str(ROOT / "notebooks/04_inventory_finance_and_capacity.ipynb"), "notebook_source"
        )
        policy_run_id = run.info.run_id
    summary = {
        "mlflow_run_id": policy_run_id,
        "model_run_id": MODEL["run_id"],
        "as_of": str(AS_OF.date()),
        "scope": "simulation_only",
        "decision_rows": len(decisions),
        "priorities": decisions.priority.value_counts().to_dict(),
        "policy_results": policy_summary.reset_index().to_dict("records"),
        "production_solver": solver,
        "production_required_units": int(production.required_units.sum()),
        "production_planned_units": int(production.planned_units.sum()),
    }
    (REPORTS / "operations_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Tracked operations run:", policy_run_id)
    print(
        "Next: reproduce these validated decisions in the daily inference notebook and only then extract the batch implementation."
    )


def main():
    import argparse
    import os
    from pathlib import Path

    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(
        description="Reproduce 04_inventory_finance_and_capacity.ipynb as a batch pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        run_policy(args.root)
    except Exception:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    main()
