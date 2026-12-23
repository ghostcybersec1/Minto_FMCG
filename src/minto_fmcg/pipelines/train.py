"""Batch orchestration extracted after successful 03_forecasting_experiments.ipynb execution.

Edit the notebook and re-extract; core feature/model/decision definitions are shared.
"""

from minto_fmcg.features.build_features import (
    FEATURES,
    KEYS,
    attach_labels,
    make_snapshot,
    make_training,
)
from minto_fmcg.models.evaluate import horizon_bucket, point_metrics
from minto_fmcg.models.train import build_model
from minto_fmcg.models.tune import suggest_parameters


def run_training(root):
    import hashlib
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
    SEED = 42
    import importlib.metadata
    import time

    import mlflow
    import mlflow.sklearn
    import optuna
    from mlflow.models import infer_signature

    PROTOCOL = json.loads((ROOT / "configs/modeling.json").read_text())
    DATA = pd.read_parquet(PROCESSED / "supermarket_daily.parquet")
    EXP = REPORTS / "experiments"
    EXP.mkdir(exist_ok=True)
    PREDICTIONS = EXP / "predictions"
    PREDICTIONS.mkdir(exist_ok=True)
    TRACK = ROOT / "mlruns"
    TRACK.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{TRACK / 'mlflow.db'}")
    client = mlflow.MlflowClient()
    experiment_name = "minto-supermarket-forecasting"
    existing = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        existing.experiment_id
        if existing
        else client.create_experiment(
            experiment_name, artifact_location=(TRACK / "artifacts" / experiment_name).as_uri()
        )
    )
    parent = mlflow.start_run(
        experiment_id=experiment_id, run_name="notebook_direct_multihorizon_sales"
    )
    PARENT_RUN_ID = parent.info.run_id
    mlflow.log_dict(PROTOCOL, "protocol.json")
    mlflow.log_artifact(str(ROOT / "configs/evaluation_plan.json"), "lineage")
    mlflow.log_artifact(str(REPORTS / "notebook_data_quality.json"), "lineage")
    mlflow.log_artifact(str(ROOT / "uv.lock"), "lineage")
    mlflow.log_artifact(str(ROOT / "notebooks/03_forecasting_experiments.ipynb"), "notebook_source")
    mlflow.set_tags(
        {
            "dataset": "supermarket/v4",
            "provenance": "synthetic",
            "target": "observed_sales",
            "workflow": "notebook_first",
            "release_scope": "research_shadow_only",
        }
    )
    mlflow.log_params(
        {
            "random_seed": SEED,
            "training_anchor_stride_days": 14,
            "forecast_horizon_days": 28,
            "tuning_origins": ",".join(PROTOCOL["tuning_origins"]),
            "calibration_origin": PROTOCOL["calibration_origin"],
            "final_origin": PROTOCOL["final_origin"],
            "cpu_threads": 4,
        }
    )
    print("Parent MLflow run:", PARENT_RUN_ID)
    print(
        {
            name: importlib.metadata.version(name)
            for name in ["mlflow", "xgboost-cpu", "lightgbm", "optuna", "scikit-learn"]
        }
    )
    first_origin = pd.Timestamp(PROTOCOL["tuning_origins"][0])
    clean_snapshot = make_snapshot(DATA, first_origin)
    corrupted = DATA.copy()
    future = corrupted.Date.gt(first_origin)
    for col in [
        "Actual_Sales_Units",
        "Closing_Inventory_Units",
        "Promotion_Active",
        "Out_Of_Stock_Flag",
        "Baseline_Demand_Units",
        "Effective_Demand_Units",
        "Received_Inventory_Units",
    ]:
        corrupted.loc[future, col] = 999999
    pd.testing.assert_frame_equal(clean_snapshot, make_snapshot(corrupted, first_origin))
    assert not set(FEATURES) & {
        "y",
        "target_stockout",
        "Effective_Demand_Units",
        "Baseline_Demand_Units",
    }
    del corrupted
    folds = {}
    for origin in PROTOCOL["tuning_origins"] + [PROTOCOL["calibration_origin"]]:
        training = make_training(DATA, origin)
        validation = attach_labels(
            make_snapshot(DATA, origin), DATA, pd.Timestamp(origin) + pd.Timedelta(days=28)
        )
        assert len(validation) == 400 * 28
        folds[origin] = (training, validation)
        print(
            origin, "training rows", len(training), "validation rows", len(validation), flush=True
        )
    mlflow.log_dict(
        {"future_mutation_invariance": True, "label_cutoff_checks": True, "features": FEATURES},
        "feature_contract.json",
    )
    print("Future-mutation test and all cutoff checks passed.")
    tuning_rows = []
    progress_file = EXP / "progress.json"

    def evaluate_candidate(family, params, trial_name):
        per_fold = []
        with mlflow.start_run(run_name=trial_name, nested=True) as trial_run:
            mlflow.log_params({"family": family, **params})
            for origin in PROTOCOL["tuning_origins"]:
                train, valid = folds[origin]
                start = time.perf_counter()
                model = build_model(family, params).fit(train[FEATURES], train.y)
                prediction = np.maximum(0, model.predict(valid[FEATURES]))
                metrics = point_metrics(valid.y, prediction)
                metrics["fit_predict_seconds"] = time.perf_counter() - start
                with mlflow.start_run(run_name=f"origin_{origin}", nested=True):
                    mlflow.log_params(
                        {
                            "origin": origin,
                            "train_rows": len(train),
                            "validation_rows": len(valid),
                            "train_last_target": str(train.target_date.max().date()),
                        }
                    )
                    mlflow.log_metrics(metrics)
                    for horizon in [7, 14, 28]:
                        subset = valid.horizon.le(horizon).to_numpy()
                        mlflow.log_metrics(
                            {
                                f"h{horizon}_{k}": v
                                for k, v in point_metrics(
                                    valid.y[subset], prediction[subset]
                                ).items()
                            }
                        )
                per_fold.append({"origin": origin, **metrics})
                progress_file.write_text(
                    json.dumps(
                        {"family": family, "candidate": trial_name, "origin": origin, **metrics},
                        indent=2,
                    )
                )
                print(
                    f"{trial_name} {origin}: WAPE={metrics['wape']:.4f}, {metrics['fit_predict_seconds']:.1f}s",
                    flush=True,
                )
            cv = float(np.mean([row["wape"] for row in per_fold]))
            mlflow.log_metric("cv_wape", cv)
            mlflow.log_dict(per_fold, "origin_metrics.json")
            record = {
                "family": family,
                "params": params,
                "cv_wape": cv,
                "folds": per_fold,
                "run_id": trial_run.info.run_id,
            }
            tuning_rows.append(record)
        return record

    for family in PROTOCOL["baselines"]:
        evaluate_candidate(family, {}, family)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies = {}
    for family in PROTOCOL["families"]:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4),
            study_name=f"{PARENT_RUN_ID}_{family}",
            storage=f"sqlite:///{TRACK / 'optuna.db'}",
        )

        def objective(trial, family=family):
            params = suggest_parameters(trial, family)
            record = evaluate_candidate(family, params, f"{family}_trial_{trial.number:02d}")
            trial.set_user_attr("mlflow_run_id", record["run_id"])
            return record["cv_wape"]

        study.optimize(objective, n_trials=PROTOCOL["trials_per_family"], n_jobs=1)
        studies[family] = study
        study.trials_dataframe().to_csv(EXP / f"{family}_trials.csv", index=False)
    candidates = {
        family: min((r for r in tuning_rows if r["family"] == family), key=lambda r: r["cv_wape"])
        for family in PROTOCOL["baselines"] + PROTOCOL["families"]
    }
    leaderboard = pd.DataFrame(
        [{k: r[k] for k in ["family", "cv_wape", "run_id"]} for r in candidates.values()]
    ).sort_values("cv_wape")
    leaderboard.to_csv(EXP / "cv_leaderboard.csv", index=False)
    (EXP / "tuning_results.json").write_text(json.dumps(tuning_rows, indent=2) + "\n")
    display(leaderboard)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(leaderboard.family[::-1], leaderboard.cv_wape[::-1], color="#195f91")
    ax.set_xlabel("Mean WAPE · two chronological tuning origins (lower is better)")
    fig.tight_layout()
    fig.savefig(FIGURES / "forecast_cv_comparison.png", dpi=160)
    plt.show()
    baseline = min((candidates[name] for name in PROTOCOL["baselines"]), key=lambda r: r["cv_wape"])
    ml_candidate = min(
        (candidates[name] for name in PROTOCOL["families"]), key=lambda r: r["cv_wape"]
    )
    improvement = 1 - ml_candidate["cv_wape"] / baseline["cv_wape"]
    fold_regressions = [
        m["wape"] / b["wape"] - 1 for m, b in zip(ml_candidate["folds"], baseline["folds"])
    ]
    ml_gate = (
        improvement >= PROTOCOL["ml_promotion_min_relative_improvement"]
        and max(fold_regressions) <= PROTOCOL["ml_promotion_max_single_fold_relative_regression"]
    )
    champion = ml_candidate if ml_gate else baseline
    selection = {
        "champion_family": champion["family"],
        "params": champion["params"],
        "best_baseline": baseline["family"],
        "ml_candidate": ml_candidate["family"],
        "relative_cv_improvement": improvement,
        "fold_regressions": fold_regressions,
        "ml_gate_passed": bool(ml_gate),
        "selected_without_holdout": True,
    }
    (EXP / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    mlflow.log_dict(selection, "selection.json")
    cal_train, cal_valid = folds[PROTOCOL["calibration_origin"]]
    cal_model = build_model(champion["family"], champion["params"]).fit(
        cal_train[FEATURES], cal_train.y
    )
    cal_pred = np.maximum(0, cal_model.predict(cal_valid[FEATURES]))
    calibration = {}
    buckets = horizon_bucket(cal_valid.horizon)
    for bucket in ["1_7", "8_14", "15_28"]:
        residual = np.abs(cal_valid.y.to_numpy()[buckets == bucket] - cal_pred[buckets == bucket])
        level = min(
            1,
            np.ceil((len(residual) + 1) * PROTOCOL["prediction_interval_coverage"]) / len(residual),
        )
        calibration[bucket] = float(np.quantile(residual, level, method="higher"))
    mlflow.log_dict(calibration, "interval_calibration.json")
    display(pd.Series(selection).to_frame("selection"))
    display(pd.Series(calibration).to_frame("absolute_error_radius"))
    quantile_params = {**candidates["lightgbm"]["params"], "objective": "quantile"}
    quantile_calibration = []
    for alpha in [0.1, 0.5, 0.9]:
        with mlflow.start_run(run_name=f"quantile_{alpha}_calibration", nested=True):
            model = build_model("lightgbm", {**quantile_params, "alpha": alpha}).fit(
                cal_train[FEATURES], cal_train.y
            )
            prediction = np.maximum(0, model.predict(cal_valid[FEATURES]))
            residual = cal_valid.y.to_numpy() - prediction
            loss = float(np.mean(np.maximum(alpha * residual, (alpha - 1) * residual)))
            mlflow.log_params({"alpha": alpha, **quantile_params})
            mlflow.log_metric("calibration_pinball_loss", loss)
            quantile_calibration.append({"alpha": alpha, "pinball_loss": loss})
    display(pd.DataFrame(quantile_calibration))
    final_origin = pd.Timestamp(PROTOCOL["final_origin"])
    final_train = make_training(DATA, final_origin)
    final_valid = attach_labels(
        make_snapshot(DATA, final_origin), DATA, final_origin + pd.Timedelta(days=28)
    )
    access_file = EXP / "holdout_access.json"
    prior_access = json.loads(access_file.read_text()) if access_file.exists() else []
    prior_access.append(
        {
            "run_id": PARENT_RUN_ID,
            "opened_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "selection": selection,
            "purpose": "fixed-protocol final assessment or reproduction",
        }
    )
    access_file.write_text(json.dumps(prior_access, indent=2) + "\n")
    final_models = {}
    final_predictions = {}
    final_rows = []
    for family, record in candidates.items():
        with mlflow.start_run(run_name=f"{family}_final_fixed", nested=True):
            start = time.perf_counter()
            model = build_model(family, record["params"]).fit(final_train[FEATURES], final_train.y)
            prediction = np.maximum(0, model.predict(final_valid[FEATURES]))
            metrics = point_metrics(final_valid.y, prediction)
            metrics["fit_predict_seconds"] = time.perf_counter() - start
            mlflow.log_params(
                {"family": family, "selection_source": "two_tuning_origins", **record["params"]}
            )
            mlflow.log_metrics({f"holdout_{k}": v for k, v in metrics.items()})
            final_models[family] = model
            final_predictions[family] = prediction
            final_rows.append(
                {"family": family, **metrics, "selected_pre_holdout": family == champion["family"]}
            )
            print(f"Final {family}: WAPE={metrics['wape']:.4f}", flush=True)
    final_table = pd.DataFrame(final_rows).sort_values("wape")
    final_table.to_csv(EXP / "final_metrics.csv", index=False)
    display(final_table)
    pred = final_predictions[champion["family"]]
    final_output = final_valid[
        KEYS + ["Category", "origin", "target_date", "horizon", "y", "target_stockout"]
    ].copy()
    final_output["prediction"] = pred
    final_output["interval_radius"] = [calibration[b] for b in horizon_bucket(final_output.horizon)]
    final_output["lower_80"] = np.maximum(0, pred - final_output.interval_radius)
    final_output["upper_80"] = pred + final_output.interval_radius
    final_output["covered_80"] = (final_output.y >= final_output.lower_80) & (
        final_output.y <= final_output.upper_80
    )
    interval_metrics = {
        "coverage_80": float(final_output.covered_80.mean()),
        "mean_interval_width": float((final_output.upper_80 - final_output.lower_80).mean()),
    }
    qpred = []
    for alpha in [0.1, 0.5, 0.9]:
        with mlflow.start_run(run_name=f"quantile_{alpha}_final_fixed", nested=True):
            qmodel = build_model("lightgbm", {**quantile_params, "alpha": alpha}).fit(
                final_train[FEATURES], final_train.y
            )
            qp = np.maximum(0, qmodel.predict(final_valid[FEATURES]))
            qpred.append(qp)
            residual = final_valid.y.to_numpy() - qp
            mlflow.log_metric(
                "holdout_pinball_loss",
                float(np.mean(np.maximum(alpha * residual, (alpha - 1) * residual))),
            )
    qraw = np.column_stack(qpred)
    interval_metrics["raw_quantile_crossing_rows"] = int(
        ((qraw[:, 0] > qraw[:, 1]) | (qraw[:, 1] > qraw[:, 2])).sum()
    )
    qsorted = np.sort(qraw, axis=1)
    for i, name in enumerate(["q10", "q50", "q90"]):
        final_output[name] = qsorted[:, i]
    interval_metrics["quantile_coverage_80"] = float(
        ((final_output.y >= final_output.q10) & (final_output.y <= final_output.q90)).mean()
    )
    pre_origin = DATA.loc[DATA.Date.le(final_origin)].sort_values(KEYS + ["Date"]).copy()
    pre_origin["scale_error"] = (
        pre_origin.Actual_Sales_Units - pre_origin.groupby(KEYS).Actual_Sales_Units.shift(7)
    ) ** 2
    scale = pre_origin.groupby(KEYS).scale_error.mean()
    series_errors = (
        final_output.assign(squared_error=(final_output.prediction - final_output.y) ** 2)
        .groupby(KEYS)
        .squared_error.mean()
    )
    valid_scale = scale.gt(0) & scale.notna()
    interval_metrics["macro_seasonal_rmsse"] = float(
        np.sqrt(series_errors[valid_scale] / scale[valid_scale]).mean()
    )
    interval_metrics["zero_or_missing_scale_series"] = int((~valid_scale).sum())
    final_output.to_parquet(PREDICTIONS / "final_forecasts.parquet", index=False)
    mlflow.log_metrics(interval_metrics)
    display(pd.Series(interval_metrics).to_frame("holdout_result"))
    slice_rows = []
    for dimension in ["Category", "Store_ID", "target_stockout"]:
        for value, part in final_output.groupby(dimension):
            slice_rows.append(
                {
                    "dimension": dimension,
                    "value": str(value),
                    "rows": len(part),
                    **point_metrics(part.y, part.prediction),
                    "coverage_80": float(part.covered_80.mean()),
                }
            )
    for horizon in [7, 14, 28]:
        part = final_output.loc[final_output.horizon.le(horizon)]
        slice_rows.append(
            {
                "dimension": "horizon_to",
                "value": str(horizon),
                "rows": len(part),
                **point_metrics(part.y, part.prediction),
                "coverage_80": float(part.covered_80.mean()),
            }
        )
    slices = pd.DataFrame(slice_rows)
    slices.to_csv(EXP / "error_slices.csv", index=False)
    coherent = (
        final_output.groupby(["target_date", "Store_ID", "Category"])[["prediction", "y"]]
        .sum()
        .reset_index()
    )
    assert np.isclose(coherent.prediction.sum(), final_output.prediction.sum())
    coherent.to_csv(EXP / "coherent_category_store_forecasts.csv", index=False)
    base_pred = final_predictions[baseline["family"]]
    comparison = final_output.assign(
        abs_champion=np.abs(pred - final_output.y), abs_baseline=np.abs(base_pred - final_output.y)
    )
    cluster = (
        comparison.groupby("Product_ID")[["abs_champion", "abs_baseline", "y"]].sum().to_numpy()
    )
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(cluster), size=(1000, len(cluster)))
    boot = cluster[indices].sum(axis=1)
    paired_difference = (boot[:, 0] - boot[:, 1]) / boot[:, 2]
    bootstrap_interval = np.quantile(paired_difference, [0.025, 0.975]).tolist()
    oracle = DATA[KEYS + ["Date", "Effective_Demand_Units"]].rename(columns={"Date": "target_date"})
    joined = final_output.merge(oracle, on=KEYS + ["target_date"], validate="one_to_one")
    oracle_metrics = point_metrics(joined.Effective_Demand_Units, joined.prediction)
    print(
        "Paired champion minus baseline WAPE 95% product-cluster bootstrap interval:",
        bootstrap_interval,
    )
    print("Simulator-only effective-demand diagnostic:", oracle_metrics)
    display(slices)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    network = final_output.groupby("target_date")[["y", "prediction"]].sum()
    network.plot(ax=axes[0])
    axes[0].set_ylabel("Network observed units and point forecast")
    cat = slices.loc[slices.dimension.eq("Category")].sort_values("wape")
    axes[1].barh(cat.value, cat.wape, color="#195f91")
    axes[1].set_xlabel("Category holdout WAPE")
    fig.tight_layout()
    fig.savefig(FIGURES / "forecast_holdout_diagnostics.png", dpi=160)
    plt.show()
    lightgbm_pipeline = final_models["lightgbm"]
    explain_input = final_valid[FEATURES].iloc[::11]
    encoded = lightgbm_pipeline.named_steps["encode"].transform(explain_input)
    contributions = lightgbm_pipeline.named_steps["model"].predict(encoded, pred_contrib=True)
    if hasattr(contributions, "toarray"):
        contributions = contributions.toarray()
    names = lightgbm_pipeline.named_steps["encode"].get_feature_names_out()
    explanation = pd.DataFrame(
        {"feature": names, "mean_absolute_contribution": np.abs(contributions[:, :-1]).mean(axis=0)}
    )
    explanation = explanation.sort_values("mean_absolute_contribution", ascending=False)
    explanation.to_csv(EXP / "lightgbm_contributions.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    top = explanation.head(20).iloc[::-1]
    ax.barh(top.feature, top.mean_absolute_contribution, color="#195f91")
    ax.set_xlabel("Mean absolute native TreeSHAP contribution · raw model score")
    fig.tight_layout()
    fig.savefig(FIGURES / "lightgbm_explanation.png", dpi=160)
    plt.show()
    selected_model = final_models[champion["family"]]
    requirements = [
        f"{name}=={importlib.metadata.version(name)}"
        for name in [
            "mlflow",
            "numpy",
            "pandas",
            "scikit-learn",
            "lightgbm",
            "xgboost-cpu",
            "cloudpickle",
        ]
    ]
    model_info = mlflow.sklearn.log_model(
        selected_model,
        name="selected_sales_model",
        serialization_format="cloudpickle",
        signature=infer_signature(
            final_valid[FEATURES].head(5), selected_model.predict(final_valid[FEATURES].head(5))
        ),
        input_example=final_valid[FEATURES].head(5),
        pip_requirements=requirements,
    )
    registered = mlflow.register_model(model_info.model_uri, "minto-supermarket-observed-sales")
    archive = ROOT / "artifacts/models" / PARENT_RUN_ID
    archive.mkdir(parents=True, exist_ok=True)
    mlflow.sklearn.save_model(
        selected_model,
        path=str(archive / "model"),
        serialization_format="cloudpickle",
        pip_requirements=requirements,
        signature=infer_signature(final_valid[FEATURES].head(5), pred[:5]),
    )
    loaded = mlflow.sklearn.load_model(str(archive / "model"))
    np.testing.assert_allclose(
        loaded.predict(final_valid[FEATURES].head(32)),
        selected_model.predict(final_valid[FEATURES].head(32)),
    )
    model_files = []
    for path in sorted((archive / "model").rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            model_files.append({"path": str(path.relative_to(archive / "model")), "sha256": digest})
    client.set_registered_model_alias(
        "minto-supermarket-observed-sales", "research_champion", registered.version
    )
    model_manifest = {
        "files": model_files,
        "run_id": PARENT_RUN_ID,
        "model_uri": model_info.model_uri,
        "registry_name": "minto-supermarket-observed-sales",
        "registry_version": registered.version,
        "registry_alias": "research_champion",
        "family": champion["family"],
        "params": champion["params"],
        "features": FEATURES,
        "calibration": calibration,
        "trained_through": str(final_origin.date()),
        "target": "observed_sales",
        "source": "supermarket/v4",
        "scope": "research_shadow_only",
        "model_path": str((archive / "model").relative_to(ROOT)),
    }
    (archive / "manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n")
    (ROOT / "artifacts/models/current.json").write_text(json.dumps(model_manifest, indent=2) + "\n")
    summary = {
        "run_id": PARENT_RUN_ID,
        "selection": selection,
        "final_metrics": final_table.to_dict("records"),
        "interval_metrics": interval_metrics,
        "paired_wape_difference_bootstrap_95": bootstrap_interval,
        "simulator_effective_demand_diagnostic": oracle_metrics,
        "holdout_access_count": len(prior_access),
        "trials_per_family": PROTOCOL["trials_per_family"],
        "tuning_origins": PROTOCOL["tuning_origins"],
        "calibration_origin": PROTOCOL["calibration_origin"],
        "features": FEATURES,
        "model": model_manifest,
    }
    (EXP / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    mlflow.log_dict(summary, "experiment_summary.json")
    for path in EXP.glob("*.csv"):
        mlflow.log_artifact(str(path), "reports")
    for path in FIGURES.glob("*forecast*.png"):
        mlflow.log_artifact(str(path), "figures")
    mlflow.log_artifact(str(FIGURES / "lightgbm_explanation.png"), "figures")
    mlflow.end_run()
    loaded = mlflow.sklearn.load_model(str(archive / "model"))
    np.testing.assert_allclose(
        loaded.predict(final_valid[FEATURES].head(32)),
        selected_model.predict(final_valid[FEATURES].head(32)),
    )
    print("Registered research champion:", champion["family"], "version", registered.version)
    print("Saved-model reload parity passed. MLflow run:", PARENT_RUN_ID)


def main():
    import argparse
    import os
    from pathlib import Path

    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(
        description="Reproduce 03_forecasting_experiments.ipynb as a batch pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        run_training(args.root)
    except Exception:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    main()
