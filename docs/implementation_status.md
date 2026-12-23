# Implemented ML engineering and verification

## Notebook-first workflow

Notebook 01 directly audits and prepares the data. Notebook 02 implements operational/financial analysis and segmentation. Notebook 03 implements the feature snapshots, model search space, experiment loop, validation, calibration and final assessment. Notebook 04 implements decision policies and capacity allocation. Notebook 05 implements the repeatable daily job. Reusable definitions were extracted only after execution; tests verify notebook/script parity.

The Seaborn import is present in both notebook 02 setup and the segmentation cell. The exact previously failing order (setup → operating data → segmentation, skipping category plotting) was executed successfully. A fresh notebook runner now puts its IPC sockets and connection file in a temporary directory, explicitly shuts down its own kernel and removes its runtime files. It does not manage the user's editor/Jupyter kernels.

## Experiments

MLflow uses `mlruns/mlflow.db` with separate experiments for business analysis, forecasting, operating policy and daily runs. Optuna studies use `mlruns/optuna.db`. A completed forecast comparison includes 8 trials for each tree family, 2 tuning origins per trial, 3 baselines, independent calibration, 5 final point-model evaluations and 3 final quantile models. Nested runs preserve fold metrics and parameters; source manifests, protocol, lockfile, notebook source and figures are logged.

The main target is observed sales; all simulator oracle-demand fields are excluded from features. Future-value mutation tests confirm that features at an origin cannot change when future sales/promotion/inventory/oracle fields are altered. Fitting cutoffs limit both feature history and training labels. Model selection was frozen before the holdout; the access ledger also records subsequent fixed-protocol reruns, which are reproduction rather than new independent evidence.

LightGBM's final WAPE is 0.310157, versus 0.318190 for the strongest baseline. Its calibrated 80% interval coverage is 0.804821. Product-cluster bootstrap differences and category/store/horizon/stockout error slices are retained in the reports. Native LightGBM TreeSHAP contributions are explanatory diagnostics and not causal effects.

## Operating output

Each dated job produces 11,200 forecast rows for 400 product-location series, operations and finance tables, a scenario production allocation, a review queue, management metrics, drift/freshness/model-age monitoring and an interactive HTML report. A later day's observations score the earlier day's eligible forecasts. Previously published future outcomes are never scored early.

The job validates quantity/balance/continuity, model and output hashes, feature order, source domain, date coverage and policy/model consistency. Publication is atomic. A content-derived run identity makes reruns verifiable; the latest pointer never moves backward for a historical backfill. Monitoring selects the most recent genuinely earlier forecast origin even after a same-day rerun or backfill.

Inventory scenarios use declared pack sizes, lead-time draws, fresh initial lots and full-price latent demand. Cost/service tradeoffs remain visible. The capacity allocation has integer cases, binary setups, line-time constraints and a material budget; an independent matrix check verifies feasibility. Missing real factory inputs are not fabricated as observed facts.

## Serving and job management

FastAPI serves verified snapshots, filtered/paginated forecasts, department views, model metrics and an HTML report. It can launch a daily job and expose persisted status. Review actions are append-only events and cannot execute external orders. Shared local bearer-key authentication is available; company identity/RBAC/tenant separation remains a pilot requirement.

The job store is a single-worker local SQLite implementation with bounded pending jobs, explicit retry of failed/interrupted work, restart recovery and a shared CLI/API writer lock. It is not a distributed scheduler. No recurring OS or cloud schedule has been created. Containers and local Compose isolate the runtime; Kubeflow requires a separately chosen cluster and operational deployment plan.

## Validation scope

Automated tests cover acquisition integrity, archive traversal, stock continuity, temporal feature isolation, train-label cutoffs, notebook/script parity, saved-model loading, output integrity, API authentication/filtering/pagination, job deduplication/recovery, review events, failed-run preservation and notebook-kernel cleanup. Local benchmark integration tests skip only when the required local data/model are absent; they run in this workspace.

The source lock currently emits pandas/NumPy timedelta deprecation warnings on some operations. Current calculations and regression tests pass; dependency migration should be separately tested against stored model predictions. This is recorded as a maintenance item, not silently hidden.

## Streamlit workspace

Seven interactive views consume the API; the UI does not fit models or bypass publication checks. Product/store demand plots combine published-input history with point forecasts and daily uncertainty bands. Inventory filters lead into a validated planner form; recorded reviews stay in the append-only API store. Job controls submit requests and inspect persisted status. Finance separates observed trailing-period contribution from proposed outlay; production exposes saved assumptions and capacity gaps.

Streamlit AppTest exercises all pages, store/product filters, review validation and submission, daily-job submission/reuse and a service-outage empty state. API tests verify history ends at the published cutoff and refuses a changed source. Client pagination rejects mixed snapshot versions. Planner/job tests use isolated stores rather than inventing actions in the research workspace.

## Completed verification

`make test` passed all 36 tests. The final UI date-label change also passed the five dashboard tests. Browser checks exercised all seven views at desktop size and checked mobile layout without page overflow; no JavaScript errors were reported. The Docker image built successfully, loaded the saved model, reproduced all 28 checked host predictions within 1e-12 tolerance and rendered all seven Streamlit views against the local API with a read-only filesystem/workspace mount. Compose configuration validation passed. [Recorded service evidence](../reports/service_verification.json) includes the publication, job identity, HTTP checks and image ID.

## Incremental data updates

Notebook 06 implements and executes parsing, normalization, key alignment, correction checks and source-specific analysis before extraction into `data/ingestion.py`. The API and Streamlit Data & uploads view add durable jobs and immutable history publication. New company sources are logically isolated. Full supermarket updates trigger the existing daily pipeline; missing dates, partial batches and model-qualification failures retain the prior serving publication. The daily snapshot now binds its exact history path as well as its hash.

Tests exercise raw-byte preservation, duplicate/replay handling, explicit corrections, stale updates, invalid batches, returns, inventory balance semantics, generic mixed-currency tables, restart recovery, notebook parity and a real split-delivery forecast refresh.

The completed data-update change passes 51 tests. A browser exercise created an isolated source, uploaded a CSV, mapped fields, submitted the import and displayed its analysis chart without JavaScript errors. Initializing the existing 100,000-row benchmark history preserved every one of 11,200 forecast points and interval bounds within 1e-12 tolerance, while producing a tracked history version and automatic daily publication. The updated Docker image rendered all eight dashboard views. [Import verification](../reports/import_verification.json) records the tested publication and image.
