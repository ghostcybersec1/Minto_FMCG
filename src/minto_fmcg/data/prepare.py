"""Batch orchestration extracted after successful 01_data_audit.ipynb execution.

Edit the notebook and re-extract; core feature/model/decision definitions are shared.
"""


def run_preparation(root):
    import hashlib
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display

    ROOT = Path(root).resolve()
    PROCESSED = ROOT / "data/processed"
    REPORTS = ROOT / "reports"
    FIGURES = REPORTS / "figures"
    for directory in [PROCESSED, REPORTS, FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.max_columns", 24)
    plt.style.use("seaborn-v0_8-whitegrid")
    catalog = json.loads((ROOT / "configs/sources.json").read_text())["sources"]
    snapshots, provenance = ({}, [])
    for name, specification in catalog.items():
        version = specification.get("revision") or f"v{specification.get('version', 'competition')}"
        path = ROOT / "data/raw" / name / version
        if not path.exists():
            provenance.append({"source": name, "status": "unavailable", "version": version})
            continue
        manifest = json.loads((path / "manifest.json").read_text())
        for entry in manifest["files"]:
            with (path / entry["path"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            assert digest == entry["sha256"], f"Corrupted input: {name}/{entry['path']}"
        snapshots[name] = path
        provenance.append(
            {
                "source": name,
                "status": "verified",
                "version": version,
                "manifest_sha256": hashlib.sha256(
                    (path / "manifest.json").read_bytes()
                ).hexdigest(),
                "origin": specification["provenance"],
                "license": specification["license"],
            }
        )
    display(pd.DataFrame(provenance))

    def normalize_operations(frame):
        frame = frame.copy()
        frame["Date"] = pd.to_datetime(
            frame["Date"].astype(str).str.replace("/", "-", regex=False),
            format="%Y-%m-%d",
            errors="raise",
        )
        frame["Category"] = frame["Category"].str.strip().str.lower()
        return frame.sort_values(["Store_ID", "Product_ID", "Date"]).reset_index(drop=True)

    raw = pd.read_csv(snapshots["supermarket"] / "inventory_management.csv")
    ops = normalize_operations(raw)
    reference = normalize_operations(
        pd.read_csv(snapshots["supermarket"] / "inventory_management_ref.csv")
    )
    pd.testing.assert_frame_equal(ops, reference)
    keys = ["Store_ID", "Product_ID", "Date"]
    assert not ops.duplicated(keys).any()
    assert not ops[keys].isna().any().any()
    assert ops.groupby(["Store_ID", "Product_ID"]).size().eq(250).all()
    assert ops["Date"].nunique() == 250
    assert ops["Category"].nunique() == 13
    prior_close = ops.groupby(["Store_ID", "Product_ID"])["Closing_Inventory_Units"].shift()
    quality = {
        "closing_balance_errors": int(
            (
                ops.Closing_Inventory_Units
                != ops.Opening_Inventory_Units - ops.Actual_Sales_Units - ops.Units_Wasted
            ).sum()
        ),
        "opening_continuity_errors": int(
            (
                prior_close.notna()
                & (ops.Opening_Inventory_Units != prior_close + ops.Received_Inventory_Units)
            ).sum()
        ),
        "sales_availability_errors": int(
            (ops.Actual_Sales_Units > ops.Opening_Inventory_Units).sum()
        ),
        "sales_simulation_errors": int(
            (
                ops.Actual_Sales_Units
                != np.minimum(ops.Opening_Inventory_Units, ops.Effective_Demand_Units)
            ).sum()
        ),
        "stockout_flag_errors": int(
            (
                ops.Out_Of_Stock_Flag
                != (ops.Effective_Demand_Units > ops.Opening_Inventory_Units).astype(int)
            ).sum()
        ),
        "revenue_errors": int(
            (
                abs(
                    ops.Sales_Revenue_USD
                    - ops.Actual_Sales_Units
                    * ops.Base_Price_USD
                    * (1 - ops.Applied_Discount_Percent / 100)
                )
                > 0.011
            ).sum()
        ),
        "waste_value_errors": int(
            (
                abs(ops.Waste_Financial_Loss_USD - ops.Units_Wasted * ops.Cost_Price_USD) > 0.011
            ).sum()
        ),
        "missing_tracked_expiry": int(
            (ops.Expiry_Applicable.eq(1) & ops.Days_To_Expiry.isna()).sum()
        ),
    }
    assert not any(quality.values()), quality
    for field in [
        "Actual_Sales_Units",
        "Opening_Inventory_Units",
        "Closing_Inventory_Units",
        "Units_Wasted",
    ]:
        assert ops[field].notna().all() and ops[field].ge(0).all()
    normalization = {
        "slash_dates": int(raw.Date.str.contains("/").sum()),
        "raw_categories": int(raw.Category.nunique()),
        "normalized_categories": 13,
        "alternate_csv_equivalent": True,
        "intentional_untracked_expiry_rows": int(ops.Expiry_Applicable.eq(0).sum()),
    }
    display(pd.Series(quality, name="violations").to_frame())
    display(pd.Series(normalization, name="normalization").to_frame())
    display(ops.head())
    retail_file = next(snapshots["retail_fmcg"].glob("*.csv"))
    retail = pd.read_csv(retail_file, parse_dates=["Invoice_Date"])
    retail.insert(0, "source_row_number", np.arange(2, len(retail) + 2))
    retail["currency"] = "INR"
    retail["provenance_mode"] = "synthetic_educational"
    retail_quality = {
        "rows": len(retail),
        "repeated_invoice_excess": int(retail.Invoice_ID.duplicated().sum()),
        "exact_duplicate_records": int(retail.drop(columns="source_row_number").duplicated().sum()),
        "missing_customer_age": int(retail.Customer_Age.isna().sum()),
    }
    for expected, actual in [
        (retail.Units * retail.Selling_Price, retail.Revenue),
        (retail.Units * retail.Cost_Price, retail.Cost),
        (retail.Revenue - retail.Cost, retail.Margin),
    ]:
        assert np.allclose(expected, actual, atol=0.01)
    display(pd.Series(retail_quality).to_frame("finding"))
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=4")
    fresh = snapshots["freshretail"] / "data"
    fresh_rows = []
    for split in ["train", "eval"]:
        path = str(fresh / f"{split}.parquet")
        row = con.execute(
            "SELECT count(*), min(dt), max(dt), count(distinct (store_id,product_id)), count(*)-count(distinct (store_id,product_id,dt)) FROM read_parquet(?)",
            [path],
        ).fetchone()
        fresh_rows.append(
            dict(
                zip(["rows", "first_date", "last_date", "series", "duplicate_keys"], row),
                split=split,
            )
        )
        assert row[-1] == 0
    fresh_discount = con.execute(
        "SELECT min(discount),max(discount),count(*) FILTER(WHERE discount=0),count(*) FILTER(WHERE discount>1) FROM read_parquet(?)",
        [str(fresh / "train.parquet")],
    ).fetchone()
    con.close()
    display(pd.DataFrame(fresh_rows))
    print("Training discount min/max/zero-count/above-one-count:", fresh_discount)
    ops["currency"] = "USD"
    ops["provenance_mode"] = "synthetic"
    ops.to_parquet(PROCESSED / "supermarket_daily.parquet", index=False)
    retail.to_parquet(PROCESSED / "retail_transactions.parquet", index=False)
    quality_report = {
        "source_manifests": provenance,
        "operations_checks": quality,
        "normalization": normalization,
        "retail_findings": retail_quality,
        "freshretail_structural": fresh_rows,
        "notebook": "01_data_audit.ipynb",
        "raw_changed": False,
    }
    (REPORTS / "notebook_data_quality.json").write_text(
        json.dumps(quality_report, indent=2, default=str) + "\n"
    )
    print("Wrote canonical research inputs and reports/notebook_data_quality.json")


def main():
    import argparse
    import os
    from pathlib import Path

    os.environ.setdefault("MPLBACKEND", "Agg")
    parser = argparse.ArgumentParser(
        description="Reproduce 01_data_audit.ipynb as a batch pipeline"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        run_preparation(args.root)
    except Exception:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    main()
