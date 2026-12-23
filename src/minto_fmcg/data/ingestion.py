"""Notebook-derived data/ingestion; edit the notebook first, then re-export."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyarrow.parquet as pq

IMPORT_KINDS = {
    "daily_operations": [
        "Date",
        "Store_ID",
        "Product_ID",
        "Product_Name",
        "Category",
        "Actual_Sales_Units",
        "Opening_Inventory_Units",
        "Closing_Inventory_Units",
        "Received_Inventory_Units",
        "Units_Wasted",
        "Sales_Revenue_USD",
        "Waste_Financial_Loss_USD",
        "Base_Price_USD",
        "Cost_Price_USD",
        "Is_Perishable",
        "Expiry_Applicable",
        "Promotion_Active",
        "Out_Of_Stock_Flag",
        "Delivery_Lead_Time_Days",
        "Standard_Shelf_Life_Days",
    ],
    "daily_sales": ["Date", "Store_ID", "Product_ID", "Sales_Units"],
    "sales_transactions": ["Record_ID", "Date", "Store_ID", "Product_ID", "Sales_Units"],
    "inventory_snapshots": ["Date", "Store_ID", "Product_ID", "On_Hand_Units"],
    "general_table": [],
}

IMPORT_OPTIONAL = [
    "Product_Name",
    "Category",
    "Revenue",
    "Unit_Cost",
    "Event_Type",
    "currency",
    "provenance_mode",
]

IMPORT_MAX_ROWS = 250000

IMPORT_MAX_BYTES = 64 * 1024 * 1024


class ImportProblem(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or []


def import_keys(profile):
    if profile["kind"] == "sales_transactions":
        return ["Record_ID"]
    if profile["kind"] == "general_table":
        return profile["keys"]
    return ["Store_ID", "Product_ID", "Date"]


def read_import_file(path, sheet=0):
    path = Path(path)
    if path.stat().st_size > IMPORT_MAX_BYTES:
        raise ImportProblem("Upload exceeds the 64 MiB limit")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if len(header) != len(set(header)):
            raise ImportProblem("Duplicate column names in CSV header")
        frame = pd.read_csv(
            path,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False,
            skip_blank_lines=False,
            nrows=IMPORT_MAX_ROWS + 1,
        )
    elif suffix == ".parquet":
        metadata = pq.read_metadata(path)
        if metadata.num_rows > IMPORT_MAX_ROWS or metadata.num_columns > 150:
            raise ImportProblem("Parquet exceeds the row or column limit")
        if (
            sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
            > 512 * 1024 * 1024
        ):
            raise ImportProblem("Expanded Parquet exceeds the memory budget")
        frame = pd.read_parquet(path)
    elif suffix == ".xlsx":
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 128 * 1024 * 1024:
                raise ImportProblem("Expanded workbook exceeds 128 MiB")
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            if (isinstance(sheet, int) and not 0 <= sheet < len(workbook.worksheets)) or (
                isinstance(sheet, str) and sheet not in workbook.sheetnames
            ):
                raise ImportProblem("The selected Excel worksheet does not exist")
            worksheet = workbook.worksheets[sheet] if isinstance(sheet, int) else workbook[sheet]
            if worksheet.max_row > IMPORT_MAX_ROWS + 1 or worksheet.max_column > 150:
                raise ImportProblem("Worksheet exceeds the row or column limit")
            rows = []
            for row in worksheet.iter_rows():
                if any(cell.data_type == "f" for cell in row):
                    raise ImportProblem(
                        "Export calculated values before importing an Excel workbook with formulas"
                    )
                rows.append([cell.value for cell in row])
            if not rows or len(rows[0]) != len(set(rows[0])) or any(v is None for v in rows[0]):
                raise ImportProblem("Excel needs unique, nonempty column headers")
            frame = pd.DataFrame(rows[1:], columns=rows[0])
        finally:
            workbook.close()
    else:
        raise ImportProblem("Supported formats are CSV, XLSX and Parquet")
    if frame.empty or len(frame) > IMPORT_MAX_ROWS or len(frame.columns) > 150:
        raise ImportProblem("Import requires 1–250,000 rows and at most 150 columns")
    if not all(isinstance(c, str) and c.strip() for c in frame.columns):
        raise ImportProblem("Column names must be nonempty strings")
    if frame.columns.duplicated().any():
        raise ImportProblem("Column names must be unique")
    return frame


def normalize_import(frame, profile, mapping=None, date_format="%Y-%m-%d"):
    frame = frame.copy()
    mapping = mapping or {}
    if len(set(mapping.values())) != len(mapping):
        raise ImportProblem("Each source column can map to only one field")
    if set(mapping.values()) - set(frame.columns):
        raise ImportProblem("Mapped source columns are missing")
    frame = frame.rename(columns={source: target for target, source in mapping.items()})
    if frame.columns.duplicated().any():
        raise ImportProblem("Mapping creates duplicate columns; remove the ambiguous source field")
    required = list(dict.fromkeys(IMPORT_KINDS[profile["kind"]] + import_keys(profile)))
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ImportProblem(
            "Required fields are missing",
            [{"field": name, "issue": "missing_column"} for name in missing],
        )
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    changes = {}
    identifiers = set(import_keys(profile)) | {
        "Store_ID",
        "Product_ID",
        "Record_ID",
        "Product_Name",
        "Category",
        "currency",
        "provenance_mode",
        "Event_Type",
    }
    for column in identifiers & set(frame.columns) - {"Date"}:
        original = frame[column].astype("string")
        clean = original.str.strip()
        if column in {"Category", "Event_Type"}:
            clean = clean.str.lower()
        changes[column] = int((clean != original).fillna(False).sum())
        frame[column] = clean
    if "Date" in frame:
        try:
            if pd.api.types.is_datetime64_any_dtype(frame.Date):
                parsed = frame.Date
            else:
                text = frame.Date.astype("string").str.strip()
                text = text.str.replace(r" 00:00:00$", "", regex=True)
                parsed = pd.to_datetime(text, format=date_format, errors="raise")
            if (
                parsed.isna().any()
                or parsed.dt.tz is not None
                or not parsed.eq(parsed.dt.normalize()).all()
            ):
                raise ValueError("daily dates must be timezone-free midnight values")
            frame["Date"] = parsed
        except (ValueError, TypeError, AttributeError) as exc:
            raise ImportProblem(
                "Invalid business date; select its explicit format and provide date-only values"
            ) from exc
    bools = {"Is_Perishable", "Expiry_Applicable", "Promotion_Active", "Out_Of_Stock_Flag"}
    for column in bools & set(frame.columns):
        frame[column] = (
            frame[column]
            .astype("string")
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
        )
    for column in set(frame.columns) - identifiers - {"Date"}:
        if profile["kind"] != "daily_operations" and column not in {
            "Sales_Units",
            "Revenue",
            "Unit_Cost",
            "On_Hand_Units",
        }:
            frame[column] = frame[column].astype("string")
            continue
        values = frame[column]
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().sum() == values.notna().sum() and values.notna().any():
            frame[column] = numeric.astype(float)
    for field, expected in [
        ("currency", profile["currency"]),
        ("provenance_mode", profile["provenance_mode"]),
    ]:
        if field == "currency" and profile["kind"] == "general_table" and expected == "MULTI":
            continue
        if field in frame and not frame[field].eq(expected).all():
            raise ImportProblem(
                f"{field} differs from the selected workspace; no conversion or source mixing is performed"
            )
        frame[field] = expected
    nullable = {"Standard_Shelf_Life_Days"}
    problems = []
    for column in set(required) - nullable:
        invalid = frame[column].isna()
        if invalid.any():
            problems.extend(
                {"row": int(i) + 2, "field": column, "issue": "missing_value"}
                for i in np.flatnonzero(invalid)[:20]
            )
    quantities = {
        "Actual_Sales_Units",
        "Opening_Inventory_Units",
        "Closing_Inventory_Units",
        "Received_Inventory_Units",
        "Units_Wasted",
        "Sales_Units",
        "On_Hand_Units",
    }
    money = {
        "Sales_Revenue_USD",
        "Waste_Financial_Loss_USD",
        "Base_Price_USD",
        "Cost_Price_USD",
        "Revenue",
        "Unit_Cost",
    }
    numbers = (
        quantities | money | bools | {"Delivery_Lead_Time_Days", "Standard_Shelf_Life_Days"}
    ) & set(frame.columns)
    for column in numbers:
        values = pd.to_numeric(frame[column], errors="coerce")
        optional = column not in required or column in nullable
        invalid = (~np.isfinite(values) | values.lt(0)) & (
            ~frame[column].isna() if optional else True
        )
        if column in bools:
            invalid |= ~values.isin([0, 1])
        if profile["kind"] == "daily_operations" and column in quantities | {
            "Delivery_Lead_Time_Days"
        }:
            invalid |= values.mod(1).ne(0)
        if invalid.any():
            problems.extend(
                {"row": int(i) + 2, "field": column, "issue": "invalid_number"}
                for i in np.flatnonzero(invalid)[:20]
            )
        frame[column] = values
    if problems:
        raise ImportProblem("Missing or invalid field values", problems[:100])
    if profile["kind"] in {"daily_sales", "sales_transactions"}:
        if "Event_Type" not in frame:
            frame["Event_Type"] = "sale"
        if not frame.Event_Type.isin(["sale", "return"]).all():
            raise ImportProblem(
                "Event_Type must be sale or return; quantities and revenue are positive magnitudes"
            )
        if profile["kind"] == "daily_sales" and not frame.Event_Type.eq("sale").all():
            raise ImportProblem(
                "Daily sales rows represent sold units; use transaction imports for explicit returns"
            )
    if profile["kind"] == "daily_operations":
        if not frame.Closing_Inventory_Units.eq(
            frame.Opening_Inventory_Units - frame.Actual_Sales_Units - frame.Units_Wasted
        ).all():
            raise ImportProblem(
                "Stock balance failed: this source defines opening stock AFTER receipts"
            )
        if not frame.Delivery_Lead_Time_Days.between(1, 4).all():
            raise ImportProblem(
                "The qualified supermarket adapter supports observed lead-time values from 1 to 4 days"
            )
        if (
            frame.Is_Perishable.eq(1)
            & (frame.Standard_Shelf_Life_Days.isna() | frame.Standard_Shelf_Life_Days.lt(1))
        ).any():
            raise ImportProblem("Perishable goods require a positive shelf life")
        if not np.allclose(
            frame.Waste_Financial_Loss_USD,
            frame.Units_Wasted * frame.Cost_Price_USD,
            atol=0.011,
            rtol=0,
        ):
            raise ImportProblem("Waste cost reconciliation failed")
    return frame, {key: value for key, value in changes.items() if value}


def align_history(base, incoming, profile, mode="append", reason=""):
    keys = import_keys(profile)
    if mode not in {"append", "correct"}:
        raise ImportProblem("Import mode must be append or correct")
    if mode == "correct" and len(reason.strip()) < 3:
        raise ImportProblem("Corrections require a reason")
    duplicates = int(incoming.duplicated().sum())
    incoming = incoming.drop_duplicates().copy()
    if incoming.duplicated(keys, keep=False).any():
        conflicts = incoming.loc[incoming.duplicated(keys, keep=False), keys].head(20)
        raise ImportProblem(
            "Conflicting records share a business key within this upload",
            json.loads(conflicts.to_json(orient="records", date_format="iso")),
        )
    if base.empty:
        merged = incoming.copy()
        report = {
            "new_rows": len(incoming),
            "unchanged_rows": 0,
            "corrected_rows": 0,
            "exact_duplicate_rows_in_upload": duplicates,
        }
    else:
        if base.duplicated(keys).any():
            raise ImportProblem("Existing history contains ambiguous keys")
        old = base.set_index(keys)
        new = incoming.set_index(keys)
        overlap = old.index.intersection(new.index)
        comparable = list(new.columns)
        left = old.reindex(index=overlap, columns=comparable)
        right = new.loc[overlap, comparable]
        equal = (left.eq(right) | (left.isna() & right.isna())).fillna(False).all(axis=1)
        changed = overlap[~equal.to_numpy()]
        if len(changed) and mode != "correct":
            details = new.loc[changed].reset_index()[keys].head(20)
            raise ImportProblem(
                f"{len(changed)} historical keys have different values; choose a reasoned correction instead of append",
                json.loads(details.to_json(orient="records", date_format="iso")),
            )
        result = old.reindex(columns=old.columns.union(new.columns, sort=False)).copy()
        if len(changed):
            result.loc[changed, new.columns] = new.loc[changed, new.columns]
        added = new.loc[~new.index.isin(old.index)]
        merged = pd.concat([result, added], axis=0).reset_index()
        report = {
            "new_rows": len(added),
            "unchanged_rows": int(equal.sum()),
            "corrected_rows": len(changed),
            "exact_duplicate_rows_in_upload": duplicates,
        }
        if len(changed) and "Date" in incoming:
            report["earliest_corrected_date"] = str(
                new.loc[changed].reset_index().Date.min().date()
            )
    merged = merged.sort_values(keys).reset_index(drop=True)
    if profile["kind"] == "daily_operations":
        ordered = merged.sort_values(["Store_ID", "Product_ID", "Date"])
        group = ordered.groupby(["Store_ID", "Product_ID"])
        previous_stock = group.Closing_Inventory_Units.shift()
        adjacent = group.Date.diff().eq(pd.Timedelta(days=1))
        broken = adjacent & ~ordered.Opening_Inventory_Units.eq(
            previous_stock + ordered.Received_Inventory_Units
        )
        if broken.any():
            details = ordered.loc[broken, keys].head(20)
            raise ImportProblem(
                "Adjacent-day stock continuity failed; supply the matching corrected movements",
                json.loads(details.to_json(orient="records", date_format="iso")),
            )
    report["history_rows"] = len(merged)
    return merged, report


def analyze_history(frame, profile):
    summary = {
        "rows": len(frame),
        "kind": profile["kind"],
        "currency": profile["currency"],
        "unit": profile["unit"],
        "provenance_mode": profile["provenance_mode"],
        "missing_values": {c: int(n) for c, n in frame.isna().sum().items() if n},
        "forecast_status": (
            "managed_by_daily_pipeline"
            if profile["kind"] == "daily_operations"
            else "qualification_required"
        ),
    }
    tables = {
        "column_quality": pd.DataFrame(
            {
                "column": frame.columns,
                "type": [str(t) for t in frame.dtypes],
                "missing": frame.isna().sum().to_numpy(),
                "unique": frame.nunique().to_numpy(),
            }
        )
    }
    numeric = frame.select_dtypes(include="number")
    if not numeric.empty:
        tables["numeric_profile"] = numeric.describe().T.reset_index(names="column")
    if "Date" in frame:
        summary.update(
            first_date=str(frame.Date.min().date()), latest_date=str(frame.Date.max().date())
        )
    if {"Date", "Store_ID", "Product_ID"}.issubset(frame.columns):
        coverage = (
            frame.groupby(["Store_ID", "Product_ID"])
            .Date.agg(["min", "max", "nunique"])
            .reset_index()
        )
        coverage["missing_calendar_days"] = (
            (coverage["max"] - coverage["min"]).dt.days + 1 - coverage["nunique"]
        )
        summary["product_store_series"] = len(coverage)
        summary["missing_calendar_days"] = int(coverage.missing_calendar_days.sum())
        summary["complete_through"] = (
            str(coverage["max"].min().date())
            if coverage.missing_calendar_days.eq(0).all()
            else None
        )
        tables["coverage"] = coverage
    kind = profile["kind"]
    if kind in {"daily_operations", "daily_sales", "sales_transactions"}:
        units = "Actual_Sales_Units" if kind == "daily_operations" else "Sales_Units"
        revenue = "Sales_Revenue_USD" if kind == "daily_operations" else "Revenue"
        sales = frame.loc[frame.Event_Type.eq("sale")] if "Event_Type" in frame else frame
        returns = (
            frame.loc[frame.Event_Type.eq("return")] if "Event_Type" in frame else frame.iloc[:0]
        )
        summary["observed_sold_units"] = float(sales[units].sum())
        summary["observed_returned_units"] = float(returns[units].sum())
        measures = {units: "sum"}
        if revenue in sales and sales[revenue].notna().all():
            measures[revenue] = "sum"
            summary["observed_sales_revenue"] = float(sales[revenue].sum())
            if returns.empty or returns[revenue].notna().all():
                summary["observed_return_revenue"] = float(returns[revenue].sum())
        tables["daily_sales"] = sales.groupby("Date", as_index=False).agg(measures)
        tables["product_sales"] = (
            sales.groupby(["Store_ID", "Product_ID"], as_index=False)
            .agg(measures)
            .sort_values(units, ascending=False)
        )
        weekday = (
            sales.assign(weekday=sales.Date.dt.day_name())
            .groupby("weekday", as_index=False)
            .agg(measures)
        )
        tables["weekday_sales"] = weekday
        summary["sales_warning"] = (
            "Unobserved dates remain missing. Sales may be constrained by availability; weekday totals depend on observed coverage."
        )
    if kind in {"daily_operations", "inventory_snapshots"}:
        stock = "Closing_Inventory_Units" if kind == "daily_operations" else "On_Hand_Units"
        latest = frame.sort_values("Date").groupby(["Store_ID", "Product_ID"]).tail(1).copy()
        tables["latest_inventory"] = latest[
            [
                c
                for c in [
                    "Date",
                    "Store_ID",
                    "Product_ID",
                    "Product_Name",
                    stock,
                    "Unit_Cost",
                    "Cost_Price_USD",
                ]
                if c in latest
            ]
        ]
        summary["latest_recorded_on_hand_units"] = float(latest[stock].sum())
        summary["inventory_snapshot_dates_differ"] = latest.Date.nunique() > 1
    return summary, tables
