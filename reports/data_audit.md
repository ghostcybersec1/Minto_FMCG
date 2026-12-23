# Initial data audit

Generated: 2026-12-22T13:34:00.970107+00:00

Structural and consistency diagnostics; no model has been trained.

## supermarket

Status: **audited**

Source: https://www.kaggle.com/datasets/sarahbrookly/supermarket-inventory-and-demand-synthetic

Use inventory_management.csv only, with explicit date/category normalization; the reference is an alternate representation, not additional observations. Raw files remain unchanged.

**supermarket**

Rows: 100,000; columns: 34.

coverage:

```json
{
  "first_date": "2025-01-01",
  "last_date": "2025-09-07",
  "days": 250,
  "stores": 4,
  "products": 100,
  "categories": 13,
  "series": 400
}
```

normalization_diagnostics:

```json
{
  "slash_formatted_dates": 200,
  "raw_date_strings": 382,
  "raw_category_labels": 26,
  "unparseable_dates": 0,
  "raw_lexical_sort_continuity_failures": 372,
  "changed_date_vs_reference": 200,
  "changed_category_vs_reference": 200
}
```

series_coverage:

```json
{
  "min_days": 250,
  "max_days": 250
}
```

observed_summary:

```json
{
  "sold_units": 1339468,
  "wasted_units": 2656,
  "stockout_days": 4250,
  "expiry_not_tracked_rows": 14000
}
```

checks:

```json
{
  "null_keys": 0,
  "null_required_values": 0,
  "closing_balance": 0,
  "sales_exceed_available": 0,
  "sales_vs_simulated_demand": 0,
  "stockout_flag": 0,
  "negative_stock_sales_waste": 0,
  "revenue_identity": 0,
  "waste_cost_identity": 0,
  "lead_time_bounds": 0,
  "unexpected_expiry_null": 0,
  "untracked_expiry_waste": 0,
  "duplicate_daily_keys": 0,
  "opening_continuity": 0
}
```

Nonzero null counts:

```json
{
  "Standard_Shelf_Life_Days": 14000,
  "Days_To_Expiry": 14000
}
```

alternate_file_difference_rows_after_normalization: 0

Limitations:

- Simulation performance is not company performance.
- 250 days do not establish annual seasonality.
- Baseline/effective demand are simulator-only evaluation evidence.

## retail_fmcg

Status: **audited**

Source: https://www.kaggle.com/datasets/arannayavadebnath/retail-fmcg-sales-dataset-2024

Educational finance/quality exercise only; do not create a SKU-store panel.

**retail_fmcg**

Rows: 100,000; columns: 21.

coverage:

```json
{
  "first_date": "2024-01-01 00:00:00",
  "last_date": "2024-12-30 23:57:00",
  "days": 365,
  "cities": 8,
  "unique_invoice_ids": 99938
}
```

checks:

```json
{
  "null_invoice_keys": 0,
  "nonpositive_units": 0,
  "negative_prices": 0,
  "revenue_identity": 0,
  "cost_identity": 0,
  "margin_identity": 0,
  "margin_fraction_identity": 0,
  "negative_inventory": 0,
  "nonpositive_lead_time": 0,
  "duplicate_invoice_ids": 62
}
```

Nonzero null counts:

```json
{
  "Customer_Age": 40081
}
```

exact_duplicate_rows: 0

Limitations:

- Publisher specifies educational use.
- No stable product ID or individual store ID.
- Margin_% is audited as a fraction, not assumed to be 0–100.

## freshretail

Status: **audited**

Source: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K

Use train for development; eval audited structurally only.

**train**

Rows: 4,500,000; columns: 19.

coverage:

```json
{
  "first_date": "2024-03-28",
  "last_date": "2024-06-25",
  "days": 90,
  "stores": 898,
  "products": 865,
  "series": 50000
}
```

series_coverage:

```json
{
  "min_days": 90,
  "max_days": 90
}
```

observed_summary:

```json
{
  "days_with_any_stockout": 1992006,
  "zero_sales_days": 200760
}
```

discount_diagnostics:

```json
{
  "minimum": 0.0,
  "maximum": 1.088,
  "zero_rows": 16039,
  "above_one_rows": 34,
  "nonfinite_rows": 0
}
```

checks:

```json
{
  "invalid_date": 0,
  "negative_sales": 0,
  "invalid_daily_sales": 0,
  "hourly_sales_length": 0,
  "hourly_status_length": 0,
  "hourly_sales_null_elements": 0,
  "hourly_status_null_elements": 0,
  "invalid_hourly_status": 0,
  "hourly_daily_sales_identity": 0,
  "invalid_stockout_hours": 0,
  "discount_outside_assumed_range": 16073
}
```

Duplicate daily keys: 0.

**eval**

Rows: 350,000; columns: 19.

coverage:

```json
{
  "first_date": "2024-06-26",
  "last_date": "2024-07-02",
  "days": 7,
  "stores": 898,
  "products": 865,
  "series": 50000
}
```

series_coverage:

```json
{
  "min_days": 7,
  "max_days": 7
}
```

Duplicate daily keys: 0.

overlapping_keys: 0

Limitations:

- Sales are normalized quantities, not currency or physical units.
- 90 training days do not establish annual seasonality.
- Stockout status is not an inventory balance.
- Discount zero/above-one semantics unresolved; do not silently clip or impute.

## m5

Status: **not_downloaded**

Source not available locally. See acquisition status and source page.
