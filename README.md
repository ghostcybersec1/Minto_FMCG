# Minto FMCG

Notebook-first ML engineering for daily retail/manufacturer planning: data reconciliation, department analysis, chronological forecasting experiments, inventory/production scenarios, repeatable inference, a FastAPI service and an interactive Streamlit workspace.

The implemented benchmark uses **100,000 simulated supermarket daily observations**, covering 400 product-location series. XGBoost, LightGBM and three baselines have been trained and compared. MLflow stores experiments, fold metrics, parameters, figures, model signatures and registered models. This is a working local research and historical-replay system; company POS/ERP/WMS connections and enterprise authorization are not yet implemented.

## Work in the notebooks first

| Notebook | Implementation and outputs |
|---|---|
| [01 · Data audit](notebooks/01_data_audit.ipynb) | Direct raw-file verification, explicit normalization, stock/finance checks, canonical Parquet tables |
| [02 · Business analysis](notebooks/02_business_analysis.ipynb) | Operations and finance metrics, ABC/XYZ and demand-pattern segmentation, sales movement, category/weekday plots, MLflow analysis run |
| [03 · Forecasting experiments](notebooks/03_forecasting_experiments.ipynb) | Origin-safe features, three baselines, 8 Optuna trials per XGBoost/LightGBM family, chronological tuning, calibration, final holdout, quantiles, TreeSHAP and model registry |
| [04 · Inventory, finance and capacity](notebooks/04_inventory_finance_and_capacity.ipynb) | Replenishment proposals, financial exposure, FEFO inventory-policy scenarios and integer capacity/budget allocation |
| [05 · Daily workflow](notebooks/05_daily_operating_workflow.ipynb) | Verified model loading, forecasts, department outputs, drift/model-age checks, scoring of prior forecasts, atomic publication and rerun checks |
| [06 · Incremental updates](notebooks/06_incremental_data_updates.ipynb) | File parsing, source contracts, alignment, duplicate/correction handling, returns, coverage and automatic analysis, executed before extraction |

The notebooks contain the implementations. Validated definitions are then extracted into `src/minto_fmcg/`; parity tests compare their syntax trees. `tools/run_notebooks.py` executes notebooks in fresh kernels, stores IPC sockets in temporary directories and shuts down only kernels it owns. Seaborn is imported in notebook 02's setup and segmentation cell so the latter can be rerun without executing the preceding plot.

## Measured forecasting results

The target is **observed sold units**, potentially censored by stockouts. Forecasts cover each of days 1–28. Two origins select parameters, a separate origin calibrates intervals, and the final origin evaluates the frozen candidates. See [the protocol](configs/modeling.json) and [experiment summary](reports/experiments/experiment_summary.json).

| Model | Tuning WAPE | Final 28-day WAPE |
|---|---:|---:|
| LightGBM | 30.93% | 31.02% |
| XGBoost | 31.09% | 31.29% |
| Croston-SBA | 31.76% | 31.82% |
| Recent 28-day mean | 32.03% | 31.97% |
| Seasonal naive | 42.03% | 42.84% |

LightGBM passed the predeclared comparison gate and is registered as `minto-supermarket-observed-sales`, alias `research_champion`. Its empirical 80% interval covered 80.48% of final observations. This modest accuracy improvement does not establish company savings or perfect forecasts. Fixed-protocol reproductions and interrupted packaging attempts remain visible in MLflow and the holdout-access ledger; they are not independent validation samples.

The inventory scenario illustrates why forecasting and operating-policy approval are separate: the calibrated-buffer scenario reduced modeled cost while reducing fill rate from about 93.3% to 89.8%. No replenishment policy is automatically approved from this comparison. [Policy results](reports/inventory_policy_comparison.csv)

## Setup and use

From this repository, using Python 3.13 and the pinned `uv.lock`:

```bash
make setup
make notebook
```

Open the notebooks in order and use the project's `.venv` kernel. Raw data already exist in this workspace. On a new checkout, download the qualified sources before notebook 01:

```bash
.venv/bin/minto-fetch supermarket retail_fmcg freshretail
```

M5 returned HTTP 403 and remains unavailable until the account has [competition access](https://www.kaggle.com/competitions/m5-forecasting-accuracy). FreshRetailNet is downloaded/audited but has not yet been modeled. The [source register](docs/data_sources.md) records provenance, restrictions and known defects. Do not join unrelated public sources into an invented business supply chain.

Once the notebook/model artifacts exist:

```bash
make daily AS_OF=2025-09-07
make api
# Separate terminal:
make dashboard
# Another terminal:
make mlflow
```

- Streamlit operations workspace: <http://127.0.0.1:8510>
- FastAPI documentation: <http://127.0.0.1:8010/docs>
- Latest interactive department report: <http://127.0.0.1:8010/v1/reports/latest>
- MLflow experiments and registry: <http://127.0.0.1:5055>

These URLs are local services started by the commands above. The date is the latest historical source date, not today's live business data. Each daily output identifies its data mode, as-of date, model version and assumptions.

## Interactive Streamlit workspace

The dashboard connects to the FastAPI service and has eight views: daily overview, demand/movement, inventory/reviews, finance, production planning, model/data health, daily jobs and Data & uploads. Users can filter stores/categories, inspect a product’s 56-day sales history and 28-day forecast, download the visible tables, record planner review actions and launch or inspect a dated daily job. Forecast intervals are shown for one product/store at a time; they are not summed into unsupported aggregate intervals.

All views show the publication date and historical simulation mode. Refresh checks the latest publication; cached reads expire after 30 seconds on interaction. Reads reject mixed publication versions. The API rejects reviews of an old publication. The dashboard does not send supplier orders or factory instructions. See the [dashboard guide](docs/dashboard.md).

## Add data and refresh automatically

Open **Data & uploads** to import CSV, XLSX or Parquet. Select or create a source workspace, inspect the file, review its mapping and click **Import and run analysis**. The system preserves raw bytes, aligns business keys, recognizes exact repeats, requires explicit reasons for corrections and publishes versioned analysis. Successful mappings are reused for later files. See the [data-update guide](docs/data_updates.md).

Complete updates to the qualified supermarket source automatically refresh forecasts, decisions, monitoring and department reports. Partial deliveries wait for complete coverage. New company sources receive the analysis supported by their fields; their forecasting models require separate qualification. Missing company data are not fabricated, and a failed update cannot replace a good serving snapshot.

## API and department workflow

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /v1/ready` | Process health and availability of a verified complete snapshot |
| `GET /v1/sales/history` | Observed product/store history, bound to the published source hash and cutoff |
| `GET /v1/scenario` | Saved inventory/capacity assumptions and solver feasibility evidence |
| `GET /v1/forecasts` | Filter/paginate forecasts by store, product and target-date range |
| `GET /v1/departments/{department}` | Operations, finance, production, management, monitoring or review queue |
| `GET /v1/models/current`, `GET /v1/models/metrics` | Registered-model identity, feature contract and measured results |
| `POST /v1/runs/daily` | Submit a dated daily job; repeated identical requests reuse its job ID |
| `GET /v1/runs/{job_id}` | Persistent queued/running/succeeded/failed/interrupted status |
| `POST /v1/reviews/events`, `GET /v1/reviews/events` | Record and inspect review actions; no external order execution |

Example request: `{"as_of":"2025-09-07"}` to `POST /v1/runs/daily`. Failed/interrupted jobs can be explicitly retried with `retry_failed:true`.

With `MINTO_API_KEY` configured, protected endpoints require `Authorization: Bearer <key>`. Without a key, they permit local clients only. This is a shared local service key, **not enterprise identity, department RBAC or tenant isolation**. Run one API worker for the local durable job store. A file lock serializes API/CLI daily writers.

## Source structure

```text
src/minto_fmcg/
  data/          acquire.py · validate.py · prepare.py · ingestion.py · workspaces.py
  features/      build_features.py
  models/        baselines.py · train.py · tune.py · evaluate.py
  decision/      inventory.py · production.py
  serving/       model.py · repository.py
  monitoring/    drift.py · performance.py
  reporting/     departments.py
  pipelines/     train.py · policy.py · bootstrap.py · daily.py · jobs.py · imports.py · cli.py · locking.py
  app/           main.py · schemas.py · client.py · dashboard.py · dashboard_views.py · data_hub.py
  utils/         artifacts.py
```

The small top-level `forecasting.py`, `decisions.py`, `daily.py`, `acquire.py` and `audit.py` files preserve existing notebook imports; implementation lives in the packages above. The structure follows the data/features/models/serving/app separation in the Telco project while retaining a project-specific Python namespace.

## Reproduce the extracted pipeline

```bash
make export        # Only after successful notebook execution
make test
make research      # prepare → tracked training → policy scenarios → two-day workflow
```

`make research` reproduces the fixed research protocol, including its previously examined final holdout. It is not unattended model promotion. `make daily` performs inference/monitoring without retuning or retraining. Daily publication uses an identity bound to inputs, model bytes, code and policy; verified identical reruns do not create duplicate outputs. A failed run preserves the previous complete publication.

The Docker image excludes data, credentials, fitted models, reports and MLflow stores. `docker build -t minto-fmcg:local .` builds the CPU environment. For local Compose use, set `MINTO_API_KEY` and run `docker compose up` from this repository. Compose mounts the workspace at its existing absolute path so current MLflow file artifact URIs remain valid. This is a local development arrangement, not a Kubernetes deployment.

FastAPI serves requests. [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/overview/) orchestrates containerized stages on a configured cluster; none has been installed or claimed here. The extracted stages provide the commands to containerize when cluster deployment is actually required.

## Evidence and remaining company integration

[Architecture and operations](docs/architecture.md) · [Data contracts](docs/data_contracts.md) · [Business delivery plan](docs/product_and_delivery.md) · [Experiment results](reports/experiments/experiment_summary.json) · [Daily-run evidence](reports/daily_workflow_summary.json) · [HTTP service verification](reports/service_verification.json)

Company use still needs governed SKU/pack mappings, actual POS and stock feeds, linked open orders/receipts, lot balances, BOM/line capacity, accounting integration, partner data permissions and an independently measured pilot. Finance currently covers sales/cost reconciliation, gross contribution, inventory value and scenario purchase exposure; GL, tax, AR/AP and payments are not connected. Production allocation uses explicit assumptions in `configs/operations_scenario.json` and is not a factory execution schedule.
