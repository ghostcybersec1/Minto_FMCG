# Minto FMCG: product and delivery plan

## Purpose and current stage

Build a repeatable operations decision system for a manufacturer, distributor and participating retailers. A Kenyan manufacturer such as Bidco or Del Monte is an illustrative user, not a data partner or an endorsed customer. The product should explain what sold, what moved, what remains, what is likely to sell next, and which action a planner should review.

The repository now includes executed analysis/modeling/decision notebooks, tracked XGBoost and LightGBM experiments, a historical daily pipeline, department reports and a local FastAPI service. ERP/POS integration and production execution are not yet connected. See [implementation evidence](implementation_status.md). Public datasets support research and integration exercises; company-specific performance requires company data and a measured pilot.

The working method follows the existing NFL, Santa and Telco projects: reproducible raw-data audit → research notebook → shared feature/training/inference code → validated service → deployment. Recurring ingestion, operational monitoring and decision feedback are additional requirements here.

## Users and decisions

| User | Daily question | Proposed output | Required company evidence |
|---|---|---|---|
| Retail/category manager | What is selling quickly, unavailable or staying too long? | Availability-adjusted sales velocity, cover, aging and expiry exceptions | POS lines, assortment/calendar, inventory, receipt and batch records |
| Distributor/warehouse planner | What should be replenished or transferred? | Ranked replenishment proposals with reason, uncertainty, MOQ and pack rounding | Open orders, stock, allocations, transit, receipts, supplier lead-time history |
| Manufacturer planner | How much can we make and deliver? | Demand plan and feasible production proposal | Orders, BOM, material availability, capacity, yield, shifts, changeovers and shelf life |
| Sales/commercial team | Which products and channels are gaining or losing share? | Comparable sales trends and promotion diagnostics | Sell-through, price/promotion history, distribution coverage; competitor data for market share |
| Finance/accounting | What is tied up in stock and where are losses occurring? | Inventory-value bridge, gross margin, waste and receivables views | Valuation method, costs, returns, taxes, invoices and payments |
| Operations lead | Where should the team act first? | Freshness-aware exception queue with owner, action, due date and outcome | Shared definitions, source coverage and authorized organization relationships |

Manufacturer shipments are **sell-in**; retailer POS is **sell-through**. Neither measures household consumption. Popularity is observed purchase behavior conditional on availability, price and assortment, not proof of consumer preference. Do not claim market share from one retailer's records.

## Product measures and definitions

All quantities require a base unit, location scope, organization, time window, source coverage and as-of timestamp. Undefined values remain null with a reason.

| Measure | Definition | Interpretation guard |
|---|---|---|
| Sales velocity | Sold base units / observed trading days; also report units / in-stock trading hours | A missing feed is not a zero-sale day; report censored periods separately |
| Fast/slow movement | Within-category velocity rank over a declared recent window, with coverage | Pack sizes and selling opportunities must be comparable; thresholds are configurable |
| Days of cover | First future day cumulative forecast demand exhausts sellable stock | Distinguish on-hand cover from projected cover with dated inbound receipts; zero forecast is undefined |
| Inventory position | Sellable on-hand + eligible inbound − committed demand | Define horizon and ensure backorders are not also counted in commitments |
| Sell-through | Sold units / declared available-to-sell supply in a period | Denominator needs opening stock, receipts and adjustments; do not infer from sales alone |
| Stock age | Time since the relevant receipt/manufacturing event, quantity-weighted by lot | Inventory age differs from shelf residence; shelf residence needs shelf-placement events |
| Expiry exposure | Sellable lot units unlikely to sell before last sellable date | Use FEFO and forecast uncertainty; never subtract expired stock twice |
| Fill rate | Units fulfilled / units requested on the agreed order cohort | Different from cycle service level and on-time delivery |
| OTIF | Orders meeting agreed full-quantity and delivery-time criteria / eligible orders | Freeze promised-date policy and treatment of split deliveries |
| Inventory turnover | Period COGS / average inventory value under one costing policy | Cannot use unit sales or incompatible currencies as substitutes |
| Gross margin | Net sales excluding tax − recognized COGS | Not net profit; payment collection is a separate accounting event |
| Forecast bias | Sum(forecast − actual) / sum(actual), when denominator is nonzero | Specify observed sales vs latent demand, horizon and censoring |

## Delivery sequence and acceptance gates

| Stage | Deliverable | Gate to advance |
|---|---|---|
| 0 — Discovery and evidence | Versioned downloads, source register, audit notebook/report, business contracts | Grain, units, coverage, licensing and missing operational fields documented; defects dispositioned |
| 1 — Trusted daily data | Source adapters, canonical Parquet tables, validation/quarantine, incremental replay, KPI notebook | Duplicate replay does not change totals; late/corrected events reconcile; stock and money balance within declared tolerances |
| 2 — Demand research | Segmentation and seasonality notebook, baselines, rolling-origin evaluation, error slices | Forecast-time availability enforced; challengers improve declared metrics across origins; runtime/memory recorded |
| 3 — Inventory simulation | Quantile-calibrated replenishment, lead-time replay, FEFO, MOQ/pack and service constraints | Policies compared on identical chronological scenarios; fill rate, lost sales, waste and cost tradeoffs visible; no use of simulator oracle inputs |
| 4 — Shared application | Read API, department views, exception workflow, tenant/location authorization | Every view exposes freshness and coverage; role isolation and decision audit pass; outcomes and overrides captured |
| 5 — Company pilot | One partner, one category, one region; POS/WMS/ERP connectors; shadow recommendations | Reconciles to business records; agreed latency/reliability targets met; users validate actionability; baseline comparison over an agreed observation period |
| 6 — Production and scale | Capacity-constrained planning, deployment, scheduling, monitoring, recovery and ownership | Feasible plans, controlled releases, restore/replay exercises, operating runbooks and measured business benefit |

Proceed through these gates rather than implement every model and service in advance. A daily forecast does not require a continuously retrained model. Ingestion and inventory exceptions can refresh more frequently than forecasting and production planning.

## Forecast evaluation protocol (before modeling)

- Forecast at SKU × location × day, with 7/14/28-day horizons initially; adapt to real lead times and planning cycles. Use separately scoped benchmarks, not an invented cross-dataset join.
- Reserve the last 28 calendar days in the synthetic panel and M5 evaluation training history for one final assessment; use multiple earlier rolling origins for development. FreshRetailNet's publisher `eval` remains reserved; use chronological origins inside `train` for selection. Freeze exact dates after structural coverage audit and before fitting models.
- Never concatenate M5 training variants or alternate synthetic versions. Fit imputers, encoders, segment thresholds, scalers, demand-recovery components and reconciliation covariance inside each development fold.
- At origin t, only data available by t enter features. Rolling statistics shift before aggregation. Future calendar may be known; future actual weather, sales, waste and stockout states are not. Promotions and prices need versions known at t.
- Establish seasonal naive, recent mean and appropriate intermittent-demand baselines. Compare a global gradient-boosted tree model and suitable statistical candidates. Deep models are experiments only if they improve measured accuracy, calibration and cost. Segmentation does not dictate a model winner; low volume alone does not imply intermittency.
- Report MAE, WAPE with zero-denominator handling, RMSSE/MASE with train-only scale and constant-series handling, bias, and pinball loss/coverage for quantiles. M5 comparisons use its official weighted hierarchical metric. Include SKU/category/store slices and distribution of errors, not only aggregate scores.
- Reconcile product and geography aggregates as **crossed/grouped dimensions**, not a single SKU→category→store chain. Bottom-up aggregation is the first coherent baseline; compare more complex reconciliation using training residuals only. Nonnegativity and quantile coherence need explicit checks.
- A stockout means observed sales may understate demand. Score latent demand only where a simulator provides it, label imputed real demand as estimated, and evaluate demand-recovery sensitivity. SHAP is an explanatory diagnostic, not evidence of causal promotion or price effects.
- Inventory-policy replay uses forecast distributions across lead time and review period. Evaluate fill rate, stockouts, waste, holding and ordering cost, with uncertain costs as scenarios. The familiar normal safety-stock equation is only a baseline under its distributional and independence assumptions; a cycle-service target is not a fill-rate target.
- Historical receipts, censored sales and markdown-dependent effective demand cannot simply stay fixed when testing a changed ordering policy. A counterfactual simulator needs an explicit demand/price-response process, receipt/lead-time process and initial inventory. Where these are assumed, report scenario results and sensitivity rather than causal savings. Separate assumptions used by the simulator from information available to the policy.
- Drift triggers investigation or a challenger run, not automatic promotion. Promotion requires chronological quality/calibration/operations checks, an archived artifact, rollback and accountable approval policy.

## Assumptions to resolve during the pilot

The initial architecture assumes daily planning and optional intraday stock updates, Africa/Nairobi business dates, and KES for a Kenyan tenant. Currency is recorded per transaction; public USD/INR data retain their original currency. Determine actual ERP/POS systems, partner data-sharing scope, refresh needs, SKU/pack mappings, service targets, cost ownership and deployment budget with the first business partner. No public dataset settles these choices.

No production order, purchase order, price or financial posting should be executed merely because a model recommends it. Begin with a planner review workflow and record recommendation → acceptance/override → execution → observed outcome.
