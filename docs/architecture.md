# Architecture and operating design

Status: the local notebook, MLflow, forecast/decision batch and FastAPI layers are implemented. See [implementation evidence](implementation_status.md) and the README for executable commands. Company connectors, enterprise identity and distributed deployment remain planned.

```mermaid
flowchart TD
    A[POS, ERP, WMS and partner feeds] --> B[Versioned raw events and snapshots]
    P[Public benchmark snapshots] --> B
    B --> C[Schema, key, time, unit and reconciliation checks]
    C --> Q[Quarantine and exception log]
    C --> D[Canonical sales, stock, orders, costs and master data]
    D --> E[As-of feature and KPI tables]
    E --> F[Rolling-origin experiments and model registry]
    F --> G[Scheduled forecasts with uncertainty]
    D --> H[Inventory and capacity state]
    G --> I[Replenishment and production proposals]
    H --> I
    E --> J[Read API and department views]
    I --> J
    J --> K[Planner decisions and overrides]
    K --> L[Approved execution and outcome events]
    L --> A
    D --> M[Freshness, reconciliation and data-quality monitoring]
    G --> N[Forecast and decision performance monitoring]
```

## Initial implementation choices

Python modules share logic with notebooks, as in the reference projects. DuckDB reads local CSV/Parquet for bounded-memory audits; notebook 01 produces canonical Parquet tables. Use `uv.lock` for the pinned environment. The validated notebook definitions now populate feature/model/inference packages. MLflow tracks training and daily runs; FastAPI serves complete snapshots, and SQLite records local jobs and review events. Deployable components and credentials remain separate from raw benchmark data.

The local data layout distinguishes `data/raw/<source>/<version>/` immutable files and manifests, `data/processed/` derived tables, `reports/` audit evidence, and `artifacts/models/` versioned research models. Download staging is separate and published only when complete. A manifest binds exact bytes, source URL, version and retrieval time. Kaggle manifests provide local integrity, not independent publisher attestation. Hugging Face Parquet downloads additionally check publisher file hashes.

No Spark/Kafka/feature-store infrastructure is required to inspect these sources. Add distributed processing or an event broker if measured volume, concurrent tenants or recovery/latency requirements justify it. Start company integration with one reliable batch export or API connector; add change-data capture/events for sources that support them.

## Company integration requirements for recurring operation

1. Pull new records using a source cursor with a declared overlap window. Retain source event ID, version, event time, ingest time and business date. Save cursor progress only after durable publication.
2. Validate schema and master-data references. Distinguish hard failures (invalid keys/units) from explainable anomalies. Quarantine with reason and source pointer; expose rejected volume. Never silently discard records.
3. Deduplicate by organization/source/event/version. Corrections append a version or a reversing event; they do not overwrite historical evidence. Reprocess affected partitions and dependent aggregates deterministically.
4. Reconcile opening balance + movements to closing balance. Missing source partitions mark affected KPIs incomplete. Late records revise the correct business date and retain the published-version history.
5. Materialize only a complete, internally consistent serving version. Readers continue using the last good snapshot on failure and see its age. Failed inputs cannot replace good forecasts with empty output.
6. Run forecasts at the agreed planning cutoff. Store origin, horizon, model version, data snapshot, quantiles and feature cutoff. Update intraday inventory separately; recalculate exceptions against existing forecasts as stock changes.
7. Track jobs, retries, durations, rejected records, input watermarks and row counts. Alert a named owner on stale or inconsistent data. Test replay, restore, upstream outage, duplicate delivery and delayed-arrival behavior before production.

The acquisition command is a manually invoked research utility, **not** the future incremental connector or a scheduler. It assumes one writer per source and refuses to silently replace an existing snapshot. A changed dataset/catalog requires an explicitly versioned snapshot. Failed source downloads return a nonzero exit code while other sources can finish.

## Company data ownership and access requirements

Manufacturer, distributor and retailer data remain separate ownership domains. Every company canonical record must have a tenant/organization scope; shared aggregates require a recorded relationship and permission. Role-based UI controls are insufficient by themselves: API and database queries must enforce tenant/location scope. Retailer A must not see Retailer B's invoices or margins. Finance-only costs and payment records need narrower authorization than product movement.

Use source-specific SKU IDs mapped to a governed product master (GTIN where available), pack-to-base-unit conversions with effective dates, locations, lot IDs and business calendars. A brand/category text match never establishes product identity. Separate manufacturers' shipment prices from retailers' selling prices. Intercompany movements are eliminated from consolidated sales, not counted twice.

## Service and release design

Implemented routes under `/v1` serve forecasts, department views, monitoring, model metrics and daily job status. Review events are append-only and reject stale run references. External business execution is disabled. Request identities and tenant scopes are mandatory in a company deployment. A future company UI should drill from network → location/category → SKU → source evidence, with data mode (`benchmark`, `simulation`, `live_partner`), as-of time and confidence clearly visible.

A release binds code revision, dependency lock, source/split manifests, feature schema, experiment metrics, model artifact and decision-policy configuration. Run ingestion contract tests, temporal-leakage tests, stock/financial reconciliation tests, authorization checks and service integration tests at their relevant stages. Production promotion is distinct from research training. Preserve the prior good release and verify rollback and backups before going live.

Latency, uptime and recovery objectives are to be agreed with the pilot partner and load-tested. A possible starting planning requirement is forecasts ready before the morning order cutoff, with intraday exception refresh where feeds permit. Do not label a historical replay or daily file upload “real time.”
