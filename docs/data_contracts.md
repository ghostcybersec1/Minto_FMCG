# Canonical data contracts (design v0.1)

These are proposed company integration contracts, not claims that the public files contain every field. Preserve original fields and units in raw data; adapters must explicitly mark missing capabilities. Version contract changes and record mappings.

## Common envelope

Required across events: `tenant_id`, `source_system`, `source_event_id`, `source_version`, `event_time_utc`, `ingested_at_utc`, `available_at_utc`, `business_date`, `timezone`, `schema_version`, `provenance_mode`, and original record pointer. `available_at` describes when information became usable and is needed for honest as-of backtests. Unknown historical availability is documented as an assumption, never fabricated as observed.

Operational amounts carry `quantity`, `uom`, `base_quantity`, effective conversion identifier and `currency` where monetary. Use decimals for money, preserve tax-exclusive/inclusive meaning, and reject unrecognized conversions. UTC timestamps plus location-local dates avoid moving transactions across trading days. Use `Africa/Nairobi` for Kenyan locations, not for all public benchmark timestamps.

## Entity and event grains

| Table | Grain / key within tenant | Minimum business fields |
|---|---|---|
| Product master | Product × effective-from version | Source SKU mapping, optional GTIN, category hierarchy, brand, base unit, pack sizes, shelf-life rule |
| Location master | Location × effective-from version | Store/DC/plant type, geography, timezone, owner, assortment and operating calendar |
| Sales line | Source transaction × line × revision | SKU, location, sold quantity, unit/net price, discount, tax, currency, return/reference flag |
| Inventory movement | Movement ID × revision | SKU, lot if available, from/to location, movement type, quantity, event time, reference order |
| Inventory snapshot | SKU × location × lot/status × observation time | On-hand, reserved, damaged/quarantined and sellable quantities with disjoint status definitions |
| Batch/lot | SKU × lot × source | Manufacture/receipt date, last sellable/expiry date, original quantity and traceability references |
| Order line | Purchase/customer/transfer order × line × revision | Ordered/confirmed quantity, order date, promised date, counterpart, unit cost/price and status |
| Receipt/delivery | Receipt × line × order-line allocation | Actual quantity and timestamp, rejected units, lot, source/destination; allow split receipts |
| Promotion/price plan | SKU × location/channel × validity × version | Planned price/mechanic, effective dates and publication timestamp |
| Cost/finance event | Ledger/invoice/payment line × revision | Account, business reference, amount, tax, currency, posting time, cost method |
| Production order | Plant × order × operation × revision | Product/BOM version, materials, yield, line, batch minimum/multiple, setup family, dates and capacity |
| Forecast | SKU × location × origin × target date × model version | Point/quantile forecast, target definition, unit, data/feature cutoff, training version |
| Decision/outcome | Recommendation ID × revision | Proposed quantity/action, constraints, reason, reviewer, override reason, executed reference and outcome |

## Non-negotiable validation rules

- Keys, types, allowed currencies/units and referenced master records validate before serving. Identify duplicate IDs with conflicting payloads separately from harmless replay.
- Returns use explicit event types and original-sale references. Negative units cannot be indiscriminately removed or mixed with new sales. Missing stock observations remain missing; a zero is an observed value.
- Reconcile **closing = opening + receipts + returns-in + transfers-in − sales − shipments/transfers-out − waste + signed adjustments**, using mutually exclusive movement types. Whether opening already includes today's receipts must be declared by each source adapter.
- Inventory snapshots are balances; never sum successive snapshots as movements. Retailer receipts and manufacturer shipments are two sides of a transfer, with transit timing, not two sales at the same ownership level.
- For inventory position, keep on-order, in-transit, reserved and backordered definitions distinct and prevent double counting. Negative inventory is an exception to investigate, not automatically corrected to zero.
- Lot quantity allocations reconcile to SKU-location balances. Products without expiry tracking have null expiry by design; this is different from an unknown expiry on a tracked perishable product. Days-to-expiry zero with no stock is not automatically an expiry event.
- Finance checks compare quantity × unit net price to net sales, net sales − COGS to gross margin, and accounting totals by currency and reporting period with agreed decimal tolerances. No implicit currency conversion or assumption that margin equals cash received.
- Realized lead time comes from matched order/receipt events, including partial orders and censoring of unreceived orders. A single `Lead_Time_Days` attribute is an assumption, not a measured distribution.
- Stock aging/shelf residence and demand are distinct. A product can sell quickly while older lots persist if rotation fails; POS and aggregate stock alone cannot establish individual shelf residence.
- All target-derived fields are forbidden at forecast time unless appropriately lagged and already available. Synthetic latent-demand columns belong only in evaluation/oracle diagnostics, never operational features.

## Public source adapters and boundaries

| Source | Candidate canonical mapping | Fields that must remain unavailable |
|---|---|---|
| Supermarket simulation | Daily sales and stock snapshots; simulated replenishment, arrivals and waste; product/store hierarchy | Real counterparties, capacity/BOM, payments, trustworthy physical batch ledger beyond published representation |
| M5 | Daily observed unit sales, product/store hierarchy, weekly prices and calendar | Stock, lost demand, shelf age, receipts, lead-time history, financial costs |
| FreshRetailNet | Daily normalized sales plus 24-hour sales/stockout arrays, encoded hierarchy and context | Physical unit conversion, monetary value, on-hand quantities, supplier orders and production |
| Retail FMCG transactions | Invoice-level educational sales, cost/margin and descriptive channel/category attributes | Stable SKU/store-level panel, physical stock-flow continuity and commercially reusable dataset |

Do not fabricate absent operational facts to make a dashboard look complete. Simulated additional inputs belong to a clearly labeled scenario configuration with assumptions and seed, separate from observed data.
