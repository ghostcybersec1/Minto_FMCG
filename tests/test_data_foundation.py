"""Regressions for silent input corruption and misleading stock reconciliation."""

import csv
import json
import zipfile
from pathlib import Path

import duckdb
import pytest

from minto_fmcg.acquire import fetch_source, safe_extract, sha256, snapshot_path, verify_snapshot
from minto_fmcg.audit import bind, supermarket_checks


def snapshot(root: Path) -> tuple[Path, dict]:
    source = {"provider": "kaggle_dataset", "ref": "example/test", "version": 1}
    path = snapshot_path(root, "test", source)
    path.mkdir(parents=True)
    file = path / "observations.csv"
    file.write_text("quantity\n1\n")
    manifest = {
        "source": source,
        "files": [{"path": file.name, "bytes": file.stat().st_size, "sha256": sha256(file)}],
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path, source


def test_rerun_verifies_without_network(tmp_path):
    path, source = snapshot(tmp_path)
    result = fetch_source(tmp_path, "test", source)
    assert result["status"] == "verified_existing"
    assert Path(result["path"]) == path


def test_same_size_corruption_is_rejected(tmp_path):
    path, source = snapshot(tmp_path)
    (path / "observations.csv").write_text("quantity\n2\n")
    with pytest.raises(ValueError, match="integrity"):
        verify_snapshot(path, source)


def test_untracked_file_is_rejected(tmp_path):
    path, source = snapshot(tmp_path)
    (path / "accidental.csv").write_text("quantity\n9\n")
    with pytest.raises(ValueError, match="file set"):
        verify_snapshot(path, source)


def test_changed_source_version_cannot_reuse_snapshot(tmp_path):
    path, source = snapshot(tmp_path)
    with pytest.raises(ValueError, match="Catalog differs"):
        verify_snapshot(path, {**source, "version": 2})


def test_zip_traversal_cannot_publish_files(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.csv", "private")
    target = tmp_path / "extracted"
    target.mkdir()
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, target)
    assert not (tmp_path / "escaped.csv").exists()


def stock_table(con, tmp_path):
    first = {
        "Date": "2025-01-01",
        "Store_ID": "A",
        "Product_ID": "B",
        "Opening_Inventory_Units": 10,
        "Actual_Sales_Units": 4,
        "Units_Wasted": 0,
        "Closing_Inventory_Units": 6,
        "Received_Inventory_Units": 10,
        "Effective_Demand_Units": 4,
        "Out_Of_Stock_Flag": 0,
        "Sales_Revenue_USD": 8,
        "Base_Price_USD": 2,
        "Applied_Discount_Percent": 0,
        "Waste_Financial_Loss_USD": 0,
        "Cost_Price_USD": 1,
        "Delivery_Lead_Time_Days": 2,
        "Expiry_Applicable": 1,
        "Standard_Shelf_Life_Days": 7,
        "Days_To_Expiry": 7,
    }
    second = {
        **first,
        "Date": "2025-01-02",
        "Opening_Inventory_Units": 8,
        "Received_Inventory_Units": 2,
        "Effective_Demand_Units": 10,
        "Actual_Sales_Units": 8,
        "Closing_Inventory_Units": 0,
        "Out_Of_Stock_Flag": 1,
        "Sales_Revenue_USD": 16,
    }
    file = tmp_path / "stock.csv"
    with file.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerows([second, first])  # Source ordering must not matter.
    bind(con, "input_stock", file)
    con.execute("CREATE TABLE stock AS SELECT * FROM input_stock")


def test_receipts_are_not_counted_twice_in_opening_balance(tmp_path):
    with duckdb.connect() as con:
        stock_table(con, tmp_path)
        assert not any(supermarket_checks(con, "stock").values())


def test_missing_receipt_is_detected_even_when_closing_balance_matches(tmp_path):
    with duckdb.connect() as con:
        stock_table(con, tmp_path)
        con.execute("UPDATE stock SET Received_Inventory_Units=0 WHERE Date='2025-01-02'")
        checks = supermarket_checks(con, "stock")
        assert checks["closing_balance"] == 0
        assert checks["opening_continuity"] == 1


def test_duplicate_day_is_detected(tmp_path):
    with duckdb.connect() as con:
        stock_table(con, tmp_path)
        con.execute("INSERT INTO stock SELECT * FROM stock WHERE Date='2025-01-02'")
        assert supermarket_checks(con, "stock")["duplicate_daily_keys"] == 1
