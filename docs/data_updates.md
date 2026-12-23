# Adding data and refreshing the tool

Open **Data & uploads** in the Streamlit sidebar. The workflow is now implemented: inspect a file, map its columns, import it, align history, compute the supported analysis, and refresh the qualified daily pipeline where applicable. Import progress updates automatically.

## First upload from a source

1. Create a workspace for that company/source/table. Declare its currency, quantity unit, business timezone and data origin. Keep unrelated businesses and public benchmarks separate.
2. Select CSV, XLSX or Parquet and click **Inspect file**. Excel supports a selected worksheet and requires exported values rather than formulas.
3. Review the column mapping and explicit date format. Download the header template if needed. Dates are business dates, not timestamps to be silently shifted between timezones.
4. Choose **Add new rows / recognize repeats**, then **Import and run analysis**.
5. Open **Updated analysis**. Import history records counts, quality issues, lineage, automatic-processing outcome and any reason a forecast publication could not advance.

Later uploads use the same workspace. Successful mappings/date formats are offered again when the corresponding columns exist. The originals, prior history versions and correction reasons are retained. Imported files and derived workspace data are excluded from Git.

## Supported table contracts

| Table | Business key | Automatically supported analysis |
|---|---|---|
| Daily sales | Store + product + business date | Observed sales trends, product/store totals, weekday totals, coverage and optional revenue |
| Sales transaction lines | Stable `Record_ID` for the line/event | The same sales views, with explicit returns counted separately |
| Inventory snapshots | Store + product + business date | Latest recorded balances and their dates; observations are never summed across dates |
| Other business table | Explicit key column(s) supplied when creating the workspace | Versioned alignment, row/column quality, missing values and structural profiling; no invented accounting or production interpretation |
| Qualified supermarket operations | Store + product + business date | Reconciliation, aligned history, analysis, and automatic forecasts/department reports when the existing model's requirements pass |

A sales transaction ID must distinguish invoice lines and revisions. An invoice number alone may repeat. `Event_Type=return` uses positive returned quantity and revenue magnitude; returns do not silently become negative sales. Daily sales inputs represent sold units. Mixed-currency generic tables may use `MULTI`; the application does not combine their amounts or infer exchange rates.

The current stock adapter expects one observed daily snapshot per product/store. Intraday events, arbitrary ledger structures, BOMs and partner-specific ERP conventions need a defined adapter before their specialized decisions can be automated. The general-table workspace can retain and profile them meanwhile. Do not map unknown values to zero or mark real company data synthetic to pass a model gate.

Limits: 64 MiB per upload, 250,000 rows and 150 columns; expanded Excel/Parquet limits also apply. UTF-8 CSV headers must be unique. Unsupported, ambiguous or invalid input is rejected with its reason.

## History alignment and corrections

- Exact repeated rows are counted and recognized. Repeated identical requests reuse their import job. Identical data do not double sales or create another history version.
- New keys append to the source's history. A changed existing key is rejected in append mode.
- Select **Correct existing records** and provide a reason to replace values at an existing key. The correction targets a specific history version; a stale correction must be refreshed. Prior versions remain immutable.
- Conflicting duplicate keys inside one file are rejected. No invoice payload is silently discarded.
- An invalid batch cannot replace the current history. Rejection details identify fields/rows or conflicting keys. Files remain available as local provenance; rejected jobs have a quarantine record where validation details are available.
- Missing days remain missing. Partial daily deliveries can accumulate across uploads. A complete watermark determines when the qualified forecast pipeline can advance.
- Import commit time records when new/corrected information became available. Old evaluation results are not rewritten as though corrections had always been known.

## What runs automatically

Every accepted upload produces a verified history version and the analysis supported by that table. Counts, inputs and versions are tracked in the `minto-data-imports` MLflow experiment. Queued/running/completed/rejected/failed/interrupted states survive service restarts. A single writer lock coordinates imports with daily jobs.

For the **supermarket research workspace**, a complete update automatically runs forecast generation, inventory/finance/production scenarios, monitoring and department publication. Partial deliveries keep the last complete publication available. Published sales history references the exact immutable input version rather than whichever file happens to be newest.

For **new company or other benchmark workspaces**, supported descriptive analysis runs immediately. Forecasting is explicitly marked as requiring qualification on that source's own data. The synthetic supermarket model is not applied to arbitrary companies. Missing production, cost, inventory or accounting fields do not become invented operational facts.

The existing model's gates still apply: 28 observed days for each active series, known model entities, matching currency/source domain and a maximum research serving age of 45 days. Corrections to its training-period history require requalification. If those gates fail, accepted history and analysis remain available, the previous complete forecast publication stays in place, and the import result explains what needs attention. Importing is not automatic model promotion.

## API integration

The same workflow is available to company export scripts through authenticated API endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /v1/data/contracts` | Required fields and supported formats |
| `GET/POST /v1/data/workspaces` | List or create source contracts |
| `POST /v1/data/uploads` | Multipart file inspection; returns an immutable upload ID |
| `POST /v1/data/imports` | Submit upload ID, workspace, mapping and update options; processing follows automatically |
| `GET /v1/data/imports/{id}` | Persistent progress and result |
| `GET /v1/data/workspaces/{id}/analysis` | Current analysis, lineage and available tables |
| `GET /v1/data/workspaces/{id}/tables/{table}` | A bounded analysis table |
| `GET /v1/data/workspaces/{id}/imports` | Recent import audit trail |

This is upload-triggered automation. It does not poll company systems or create an unattended recurring schedule. Source workspaces provide logical data separation; company identity and tenant authorization still require a deployment-specific implementation.
