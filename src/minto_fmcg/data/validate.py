"""Read-only structural and accounting audit; no models or target-based cleaning."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from minto_fmcg.data.acquire import read_catalog, sha256, snapshot_path, verify_snapshot


def ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def bind(con, table: str, path: Path) -> None:
    reader = "read_parquet" if path.suffix == ".parquet" else "read_csv_auto"
    extra = "" if reader == "read_parquet" else ", sample_size=-1"
    con.execute(
        f"CREATE OR REPLACE VIEW {ident(table)} AS SELECT * FROM {reader}({literal(path)}{extra})"
    )


def one(con, sql: str) -> dict:
    result = con.execute(sql)
    return dict(zip([x[0] for x in result.description], result.fetchone()))


def profile(con, table: str, *, structural_only: bool = False) -> dict:
    schema = con.execute(f"DESCRIBE {ident(table)}").fetchall()
    columns = [x[0] for x in schema]
    selected = [x for x in columns if x in {"dt", "store_id", "product_id"}]
    selected = selected if structural_only else columns
    expressions = ["count(*) AS rows"] + [
        f"count(*) - count({ident(c)}) AS {ident(c)}" for c in selected
    ]
    counts = one(con, f"SELECT {', '.join(expressions)} FROM {ident(table)}")
    return {
        "rows": counts.pop("rows"),
        "columns": len(columns),
        "schema": [{"name": x[0], "type": x[1]} for x in schema],
        "null_counts": counts,
        "scope": "keys and schema only; holdout targets not profiled"
        if structural_only
        else "all columns; no model fitting",
    }


def violations(con, table: str, expressions: dict[str, str]) -> dict:
    return one(
        con,
        "SELECT "
        + ", ".join(
            f"count(*) FILTER (WHERE {expression}) AS {ident(name)}"
            for name, expression in expressions.items()
        )
        + f" FROM {ident(table)}",
    )


def supermarket_checks(con, table: str) -> dict:
    checks = violations(
        con,
        table,
        {
            "null_keys": '"Date" IS NULL OR Store_ID IS NULL OR Product_ID IS NULL',
            "null_required_values": "Opening_Inventory_Units IS NULL OR Actual_Sales_Units IS NULL "
            "OR Units_Wasted IS NULL OR Closing_Inventory_Units IS NULL "
            "OR Received_Inventory_Units IS NULL OR Effective_Demand_Units IS NULL",
            "closing_balance": "Closing_Inventory_Units <> Opening_Inventory_Units "
            "- Actual_Sales_Units - Units_Wasted",
            "sales_exceed_available": "Actual_Sales_Units > Opening_Inventory_Units",
            "sales_vs_simulated_demand": "Actual_Sales_Units <> least(Effective_Demand_Units, "
            "Opening_Inventory_Units)",
            "stockout_flag": "Out_Of_Stock_Flag <> CAST(Effective_Demand_Units "
            "> Opening_Inventory_Units AS INTEGER)",
            "negative_stock_sales_waste": "least(Opening_Inventory_Units, Actual_Sales_Units, "
            "Closing_Inventory_Units, Units_Wasted, "
            "Received_Inventory_Units) < 0",
            "revenue_identity": "abs(Sales_Revenue_USD - Actual_Sales_Units * Base_Price_USD "
            "* (1 - Applied_Discount_Percent / 100.0)) > 0.011",
            "waste_cost_identity": "abs(Waste_Financial_Loss_USD - Units_Wasted "
            "* Cost_Price_USD) > 0.011",
            "lead_time_bounds": "Delivery_Lead_Time_Days NOT BETWEEN 1 AND 4",
            "unexpected_expiry_null": "Expiry_Applicable=1 AND "
            "(Standard_Shelf_Life_Days IS NULL OR Days_To_Expiry IS NULL)",
            "untracked_expiry_waste": "Expiry_Applicable=0 AND Units_Wasted <> 0",
        },
    )
    checks["duplicate_daily_keys"] = con.execute(
        f'SELECT count(*) - count(DISTINCT (Store_ID, Product_ID, "Date")) FROM {ident(table)}'
    ).fetchone()[0]
    checks["opening_continuity"] = con.execute(f"""
        SELECT count(*) FROM (
          SELECT *, lag(Closing_Inventory_Units) OVER (
            PARTITION BY Store_ID, Product_ID ORDER BY "Date") AS prior_close
          FROM {ident(table)}
        ) WHERE prior_close IS NOT NULL
          AND Opening_Inventory_Units <> prior_close + Received_Inventory_Units
    """).fetchone()[0]
    return checks


def audit_supermarket(con, path: Path) -> dict:
    primary = path / "inventory_management.csv"
    reference = path / "inventory_management_ref.csv"
    bind(con, "supermarket_raw", primary)
    bind(con, "supermarket_ref_raw", reference)
    result = profile(con, "supermarket_raw")
    for name in ("supermarket", "supermarket_ref"):
        con.execute(f"""CREATE OR REPLACE VIEW {name} AS SELECT * REPLACE (
            try_cast(replace(trim(CAST("Date" AS VARCHAR)), '/', '-') AS DATE) AS "Date",
            lower(trim(Category)) AS Category) FROM {name}_raw""")
    result["normalization_diagnostics"] = one(
        con,
        """SELECT
        count(*) FILTER (WHERE contains("Date", '/')) AS slash_formatted_dates,
        count(DISTINCT "Date") AS raw_date_strings,
        count(DISTINCT Category) AS raw_category_labels,
        count(*) FILTER (WHERE try_cast(replace("Date", '/', '-') AS DATE) IS NULL)
            AS unparseable_dates FROM supermarket_raw""",
    )
    result["normalization_diagnostics"]["raw_lexical_sort_continuity_failures"] = (
        supermarket_checks(con, "supermarket_raw")["opening_continuity"]
    )
    result["normalization_diagnostics"]["changed_date_vs_reference"] = con.execute("""
        SELECT count(*) FROM supermarket_raw s JOIN supermarket_ref_raw r USING (Record_ID)
        WHERE s."Date" <> CAST(r."Date" AS VARCHAR)""").fetchone()[0]
    result["normalization_diagnostics"]["changed_category_vs_reference"] = con.execute("""
        SELECT count(*) FROM supermarket_raw s JOIN supermarket_ref_raw r USING (Record_ID)
        WHERE s.Category <> r.Category""").fetchone()[0]
    result["coverage"] = one(
        con,
        """SELECT min("Date") AS first_date,
        max("Date") AS last_date, count(DISTINCT "Date") AS days,
        count(DISTINCT Store_ID) AS stores, count(DISTINCT Product_ID) AS products,
        count(DISTINCT Category) AS categories,
        count(DISTINCT (Store_ID, Product_ID)) AS series FROM supermarket""",
    )
    result["checks"] = supermarket_checks(con, "supermarket")
    result["series_coverage"] = one(
        con,
        """SELECT min(n) AS min_days, max(n) AS max_days
        FROM (SELECT count(DISTINCT "Date") n FROM supermarket GROUP BY Store_ID,Product_ID)""",
    )
    result["alternate_file_difference_rows_after_normalization"] = con.execute("""
        SELECT count(*) FROM (
          (SELECT * FROM supermarket EXCEPT ALL SELECT * FROM supermarket_ref)
          UNION ALL
          (SELECT * FROM supermarket_ref EXCEPT ALL SELECT * FROM supermarket)
        )""").fetchone()[0]
    result["observed_summary"] = one(
        con,
        """SELECT
        sum(Actual_Sales_Units) AS sold_units,
        sum(Units_Wasted) AS wasted_units,
        sum(Out_Of_Stock_Flag) AS stockout_days,
        count(*) FILTER (WHERE Expiry_Applicable=0) AS expiry_not_tracked_rows
        FROM supermarket""",
    )
    result["decision"] = (
        "Use inventory_management.csv only, with explicit date/category "
        "normalization; the reference is an alternate representation, "
        "not additional observations. Raw files remain unchanged."
    )
    result["limitations"] = [
        "Simulation performance is not company performance.",
        "250 days do not establish annual seasonality.",
        "Baseline/effective demand are simulator-only evaluation evidence.",
    ]
    return result


def audit_retail(con, path: Path) -> dict:
    files = list(path.glob("*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one retail transaction CSV")
    bind(con, "retail", files[0])
    result = profile(con, "retail")
    result["coverage"] = one(
        con,
        """SELECT min(Invoice_Date) AS first_date,
        max(Invoice_Date) AS last_date, count(DISTINCT CAST(Invoice_Date AS DATE)) AS days,
        count(DISTINCT City) AS cities, count(DISTINCT Invoice_ID) AS unique_invoice_ids
        FROM retail""",
    )
    result["checks"] = violations(
        con,
        "retail",
        {
            "null_invoice_keys": "Invoice_ID IS NULL OR Invoice_Date IS NULL",
            "nonpositive_units": "Units <= 0",
            "negative_prices": "Cost_Price < 0 OR Selling_Price < 0",
            "revenue_identity": "abs(Revenue - Units * Selling_Price) > 0.01",
            "cost_identity": "abs(Cost - Units * Cost_Price) > 0.01",
            "margin_identity": "abs(Margin - (Revenue - Cost)) > 0.01",
            "margin_fraction_identity": 'Revenue <> 0 AND abs("Margin_%" - Margin/Revenue) > 0.00001',
            "negative_inventory": "Stock_On_Hand < 0",
            "nonpositive_lead_time": "Lead_Time_Days <= 0",
        },
    )
    result["checks"]["duplicate_invoice_ids"] = con.execute(
        "SELECT count(*) - count(DISTINCT Invoice_ID) FROM retail"
    ).fetchone()[0]
    result["exact_duplicate_rows"] = con.execute("""SELECT
        (SELECT count(*) FROM retail) -
        (SELECT count(*) FROM (SELECT DISTINCT * FROM retail))""").fetchone()[0]
    result["decision"] = (
        "Educational finance/quality exercise only; do not create a SKU-store panel."
    )
    result["limitations"] = [
        "Publisher specifies educational use.",
        "No stable product ID or individual store ID.",
        "Margin_% is audited as a fraction, not assumed to be 0–100.",
    ]
    return result


def audit_freshretail(con, path: Path) -> dict:
    result = {"splits": {}}
    for split in ("train", "eval"):
        table = "fresh_" + split
        bind(con, table, path / "data" / (split + ".parquet"))
        item = profile(con, table, structural_only=split == "eval")
        item["coverage"] = one(
            con,
            f"""SELECT min(dt) AS first_date, max(dt) AS last_date,
            count(DISTINCT dt) AS days, count(DISTINCT store_id) AS stores,
            count(DISTINCT product_id) AS products,
            count(DISTINCT (store_id,product_id)) AS series FROM {table}""",
        )
        item["duplicate_daily_keys"] = con.execute(
            f"SELECT count(*) - count(DISTINCT (store_id,product_id,dt)) FROM {table}"
        ).fetchone()[0]
        item["series_coverage"] = one(
            con,
            f"""SELECT min(n) AS min_days, max(n) AS max_days
            FROM (SELECT count(DISTINCT dt) AS n FROM {table} GROUP BY store_id,product_id)""",
        )
        if split == "train":
            item["checks"] = violations(
                con,
                table,
                {
                    "invalid_date": "try_cast(dt AS DATE) IS NULL",
                    "negative_sales": "sale_amount < 0",
                    "invalid_daily_sales": "sale_amount IS NULL OR NOT isfinite(sale_amount)",
                    "hourly_sales_length": "len(hours_sale) <> 24 OR hours_sale IS NULL",
                    "hourly_status_length": "len(hours_stock_status) <> 24 OR hours_stock_status IS NULL",
                    "hourly_sales_null_elements": "list_count(hours_sale) <> len(hours_sale)",
                    "hourly_status_null_elements": "list_count(hours_stock_status) <> len(hours_stock_status)",
                    "invalid_hourly_status": "len(list_filter(hours_stock_status,x -> x NOT IN (0,1))) > 0",
                    "hourly_daily_sales_identity": "abs(list_sum(hours_sale) - sale_amount) > 0.00001",
                    "invalid_stockout_hours": "stock_hour6_22_cnt NOT BETWEEN 0 AND 17",
                    "discount_outside_assumed_range": "discount <= 0 OR discount > 1",
                },
            )
            item["observed_summary"] = one(
                con,
                f"""SELECT
                count(*) FILTER (WHERE stock_hour6_22_cnt > 0) AS days_with_any_stockout,
                count(*) FILTER (WHERE sale_amount=0) AS zero_sales_days FROM {table}""",
            )
            item["discount_diagnostics"] = one(
                con,
                f"""SELECT min(discount) AS minimum,
                max(discount) AS maximum, count(*) FILTER (WHERE discount=0) AS zero_rows,
                count(*) FILTER (WHERE discount>1) AS above_one_rows,
                count(*) FILTER (WHERE NOT isfinite(discount)) AS nonfinite_rows FROM {table}""",
            )
        result["splits"][split] = item
    result["overlapping_keys"] = con.execute("""SELECT count(*) FROM
        (SELECT store_id,product_id,dt FROM fresh_train
         INTERSECT SELECT store_id,product_id,dt FROM fresh_eval)""").fetchone()[0]
    result["decision"] = "Use train for development; eval audited structurally only."
    result["limitations"] = [
        "Sales are normalized quantities, not currency or physical units.",
        "90 training days do not establish annual seasonality.",
        "Stockout status is not an inventory balance.",
        "Discount zero/above-one semantics unresolved; do not silently clip or impute.",
    ]
    return result


def audit_m5(con, path: Path) -> dict:
    """Structural support for the official files once Kaggle access is available."""
    result = {"tables": {}}
    for file in sorted(path.glob("*.csv")):
        table = "m5_table"
        bind(con, table, file)
        schema = con.execute(f"DESCRIBE {table}").fetchall()
        cols = [row[0] for row in schema]
        item = {
            "rows": con.execute(f"SELECT count(*) FROM {table}").fetchone()[0],
            "columns": len(cols),
        }
        if file.name.startswith("sales_train"):
            item["day_columns"] = len([c for c in cols if c.startswith("d_")])
            item["duplicate_series"] = con.execute(
                f"SELECT count(*) - count(DISTINCT id) FROM {table}"
            ).fetchone()[0]
        result["tables"][file.name] = item
    result["decision"] = "Structural inventory only; detailed M5 adapter awaits source review."
    result["limitations"] = [
        "Do not concatenate validation and evaluation training variants.",
        "No observed inventory, lead times or production capacity.",
    ]
    return result


AUDITORS = {
    "supermarket": audit_supermarket,
    "retail_fmcg": audit_retail,
    "freshretail": audit_freshretail,
    "m5": audit_m5,
}


def run_audit(root: Path) -> dict:
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "stage": "discovery; diagnostic findings are not model release approval",
        "sources": {},
    }
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=4")
    try:
        for name, source in read_catalog(root).items():
            path = snapshot_path(root, name, source)
            if not path.exists():
                report["sources"][name] = {"status": "not_downloaded", "url": source["url"]}
                continue
            manifest = verify_snapshot(path, source)
            details = AUDITORS[name](con, path)
            report["sources"][name] = {
                "status": "audited",
                "provenance": source["provenance"],
                "license": source["license"],
                "source_url": source["url"],
                "manifest_sha256": sha256(path / "manifest.json"),
                "downloaded_bytes": sum(f["bytes"] for f in manifest["files"]),
                **details,
            }
    finally:
        con.close()
    return report


def write_report(report: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data_audit.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    lines = [
        "# Initial data audit",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "Structural and consistency diagnostics; no model has been trained.",
        "",
    ]
    for name, item in report["sources"].items():
        lines.extend([f"## {name}", "", f"Status: **{item['status']}**", ""])
        if item["status"] != "audited":
            lines.extend(
                ["Source not available locally. See acquisition status and source page.", ""]
            )
            continue
        lines.extend([f"Source: {item['source_url']}", "", item["decision"], ""])
        groups = item.get("splits", {name: item})
        for group, data in groups.items():
            lines.append(f"**{group}**")
            lines.append("")
            if "rows" in data:
                lines.append(f"Rows: {data['rows']:,}; columns: {data['columns']}.")
            for field in (
                "coverage",
                "normalization_diagnostics",
                "series_coverage",
                "observed_summary",
                "discount_diagnostics",
                "checks",
            ):
                if field in data:
                    lines.extend(
                        [
                            "",
                            f"{field}:",
                            "",
                            "```json",
                            json.dumps(data[field], indent=2, default=str),
                            "```",
                        ]
                    )
            nulls = {k: v for k, v in data.get("null_counts", {}).items() if v}
            if nulls:
                lines.extend(
                    ["", "Nonzero null counts:", "", "```json", json.dumps(nulls, indent=2), "```"]
                )
            if "duplicate_daily_keys" in data:
                lines.extend(["", f"Duplicate daily keys: {data['duplicate_daily_keys']}."])
            lines.append("")
        for field in (
            "alternate_file_difference_rows_after_normalization",
            "exact_duplicate_rows",
            "overlapping_keys",
            "tables",
        ):
            if field in item:
                lines.extend([f"{field}: {json.dumps(item[field])}", ""])
        lines.extend(["Limitations:", ""] + [f"- {x}" for x in item["limitations"]] + [""])
    (directory / "data_audit.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    report = run_audit(root)
    write_report(report, root / "reports")
    print(json.dumps({k: v["status"] for k, v in report["sources"].items()}))
    print("Wrote reports/data_audit.json and reports/data_audit.md")


if __name__ == "__main__":
    main()
