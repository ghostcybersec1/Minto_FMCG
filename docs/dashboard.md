# Streamlit operations workspace

Start the API with `make api`, then start Streamlit in another terminal with `make dashboard`. Open <http://127.0.0.1:8510>. Start `make mlflow` separately for the experiment link.

This workspace currently uses synthetic historical retail data ending on 7 September 2025. The header always shows the publication date. Values are in the source's USD, not Kenyan shillings. Company feeds and department identities have not been connected.

## Use the views

| Workspace | Daily task |
|---|---|
| Daily overview | Filter store/category, inspect stock capital and proposed spending, compare observed movement with forecast stock cover |
| Demand & movement | Select a store/product, compare observed sales with 7/14/28 forecast days, inspect daily uncertainty, stockouts and stock history |
| Inventory & reviews | Filter proposals, inspect units/cost/cover, enter a reviewer and reason, record an acknowledgement, rejection, information request or external-review approval |
| Finance | Inspect revenue, sold-goods cost, waste and contribution for the past 28 days; distinguish these from purchasing and margin scenarios |
| Production planning | Inspect planned/unmet units and material spending; open the saved pack/line/budget assumptions and feasibility result |
| Model & data health | Compare fixed-holdout model errors, interval coverage, drift and actual outcomes for earlier forecasts; open MLflow |
| Data & uploads | Import CSV/Excel/Parquet, map fields, align source history and inspect automatic analysis/results; [guide](data_updates.md) |
| Daily jobs | Submit a business date, inspect persistent status, explicitly retry a failed/interrupted request, or look up an existing job ID |

Table downloads contain the current selection and include the publication ID in the filename. Use **Refresh workspace** after a new daily run or planner action. Cached views refresh on interaction after 30 seconds; this is not an automatically streaming live-data feed.

Review decisions are recorded for a specific published proposal. They do not execute a purchase order, accounting entry or production instruction. A stale proposal must be refreshed before review. Reviewer names are self-entered in this local prototype, not verified company identities.

Observed sales may be constrained by stockouts; low sales alone do not establish low preference. Daily forecast intervals are not summed into horizon or network confidence bands. Production inputs remain illustrative and are displayed as assumptions.

## Runtime configuration

The dashboard uses `MINTO_API_URL` (default `http://127.0.0.1:8010`) and `MINTO_MLFLOW_URL` (default `http://127.0.0.1:5055`). If the API uses `MINTO_API_KEY`, set the same environment variable for the dashboard. The bearer key stays in the server-side client; do not place it in source code or browser query strings.

The supplied commands bind both services to localhost. The dashboard does not yet implement user login or departmental authorization. Company deployment requires identity, scope enforcement and appropriate access to finance data. Local Compose starts the API, dashboard and MLflow on ports 8010, 8510 and 5055 respectively after `MINTO_API_KEY` is configured.

A service outage shows an explicit empty state rather than fallback figures. Pagination checks publication identity across responses. Sales history verifies the processed file against the published source hash and stops at the publication cutoff. New model registration alone does not change an already published forecast.
