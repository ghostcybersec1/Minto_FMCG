"""Read only complete verified daily snapshots; never partially staged output."""

import json
from pathlib import Path

import pandas as pd

from minto_fmcg.utils.artifacts import file_digest, verify_daily_snapshot


class SnapshotRepository:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.output = self.root / "artifacts/daily"

    def latest(self) -> tuple[Path, dict]:
        pointer = json.loads((self.output / "latest.json").read_text())
        path = (self.output / pointer["relative_path"]).resolve()
        if not path.is_relative_to(self.output.resolve()):
            raise ValueError("Invalid snapshot location")
        manifest = verify_daily_snapshot(path)
        if manifest["run_key"] != pointer["run_key"]:
            raise ValueError("Published pointer does not match its snapshot")
        return path, manifest

    @staticmethod
    def metadata(manifest: dict) -> dict:
        return {k: manifest[k] for k in ["run_key", "as_of", "model_run_id", "mode"]}

    def forecasts(self, store_id=None, product_id=None, start=None, end=None, offset=0, limit=100):
        path, manifest = self.latest()
        frame = pd.read_parquet(path / "forecasts.parquet")
        if store_id is not None:
            frame = frame.loc[frame.Store_ID.eq(store_id)]
        if product_id is not None:
            frame = frame.loc[frame.Product_ID.eq(product_id)]
        if start is not None:
            frame = frame.loc[frame.target_date.ge(pd.Timestamp(start))]
        if end is not None:
            frame = frame.loc[frame.target_date.le(pd.Timestamp(end))]
        total = len(frame)
        frame = frame.sort_values(["target_date", "Store_ID", "Product_ID"]).iloc[
            offset : offset + limit
        ]
        return {
            "metadata": self.metadata(manifest),
            "total": total,
            "offset": offset,
            "limit": limit,
            "records": json.loads(frame.to_json(orient="records", date_format="iso")),
        }

    def department(self, name: str, offset=0, limit=100):
        path, manifest = self.latest()
        if name in {"management", "monitoring"}:
            return {
                "metadata": self.metadata(manifest),
                "data": json.loads((path / f"{name}.json").read_text()),
            }
        files = {
            "operations": "operations.csv",
            "finance": "finance.csv",
            "production": "production_scenario.csv",
            "reviews": "review_queue.csv",
        }
        frame = pd.read_csv(path / files[name])
        return {
            "metadata": self.metadata(manifest),
            "total": len(frame),
            "offset": offset,
            "limit": limit,
            "records": json.loads(frame.iloc[offset : offset + limit].to_json(orient="records")),
        }

    def sales_history(self, store_id, product_id, days=56):
        _, manifest = self.latest()
        source = (
            self.root / (manifest.get("input_path") or "data/processed/supermarket_daily.parquet")
        ).resolve()
        if not source.is_relative_to(self.root.resolve()):
            raise ValueError("Published history must be inside this workspace")
        if file_digest(source) != manifest["input_sha256"]:
            raise ValueError("Source data changed; publish a daily run before viewing its history")
        columns = [
            "Date",
            "Store_ID",
            "Product_ID",
            "Product_Name",
            "Category",
            "Actual_Sales_Units",
            "Sales_Revenue_USD",
            "Closing_Inventory_Units",
            "Units_Wasted",
            "Waste_Financial_Loss_USD",
            "Out_Of_Stock_Flag",
        ]
        end = pd.Timestamp(manifest["as_of"])
        frame = pd.read_parquet(
            source,
            columns=columns,
            filters=[
                ("Store_ID", "==", store_id),
                ("Product_ID", "==", product_id),
                ("Date", ">=", end - pd.Timedelta(days=days - 1)),
                ("Date", "<=", end),
            ],
        ).sort_values("Date")
        if file_digest(source) != manifest["input_sha256"]:
            raise ValueError("Source data changed while reading; refresh after publication")
        return {
            "metadata": self.metadata(manifest),
            "total": len(frame),
            "records": json.loads(frame.to_json(orient="records", date_format="iso")),
        }

    def assumptions(self):
        path, manifest = self.latest()
        return {
            "metadata": self.metadata(manifest),
            "scenario": json.loads((path / "scenario.json").read_text()),
            "solver": json.loads((path / "production_solver.json").read_text()),
        }
