"""Import contracts, source isolation, replay, correction and automatic execution."""

import ast
import inspect
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from minto_fmcg.app.main import create_app
from minto_fmcg.data.ingestion import (
    ImportProblem,
    align_history,
    analyze_history,
    normalize_import,
)
from minto_fmcg.data.workspaces import current_history
from minto_fmcg.pipelines.daily import run_daily
from minto_fmcg.pipelines.imports import ImportStore, execute_import, publish_history

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def imports_api(tmp_path, monkeypatch):
    import minto_fmcg.pipelines.imports as imports_module

    monkeypatch.setattr(imports_module, "track_import", lambda *args: "test-tracking-run")
    with TestClient(create_app(tmp_path, api_key="import-test")) as client:
        client.headers["Authorization"] = "Bearer import-test"
        profile = {
            "id": "company_sales",
            "name": "Contract fixture",
            "kind": "sales_transactions",
            "currency": "KES",
            "unit": "units",
            "provenance_mode": "company",
            "source_system": "fixture-POS",
            "keys": [],
            "timezone": "Africa/Nairobi",
        }
        assert client.post("/v1/data/workspaces", json=profile).status_code == 201
        yield client, tmp_path


def upload(client, text, name="sales.csv"):
    response = client.post("/v1/data/uploads", files={"file": (name, text.encode())})
    assert response.status_code == 201, response.text
    return response.json()["upload_id"]


def submit(client, upload_id, workspace="company_sales", **options):
    response = client.post(
        "/v1/data/imports", json={"workspace": workspace, "upload_id": upload_id, **options}
    )
    assert response.status_code == 202, response.text
    return client.get("/v1/data/imports/" + response.json()["id"]).json()


SALES = "Record_ID,Date,Store_ID,Product_ID,Sales_Units,Revenue\n001,2025-09-01,A,X,5,500\n002,2025-09-02,A,X,4,400\n"


def test_upload_align_analysis_replay_and_raw_provenance(imports_api):
    client, root = imports_api
    identifier = upload(client, SALES)
    first = submit(client, identifier)
    assert first["status"] == "completed", first
    assert first["result"]["changes"]["new_rows"] == 2
    assert first["result"]["automation"]["forecast_status"] == "qualification_required"
    assert (root / "data/raw/uploads" / identifier).read_text() == SALES
    second = submit(client, identifier)
    assert first["id"] == second["id"]
    path, manifest = current_history(root, "company_sales")
    frame = pd.read_parquet(path)
    assert frame.Record_ID.tolist() == ["001", "002"]
    assert len(frame) == 2 and manifest["source_upload"] == identifier
    analysis = client.get("/v1/data/workspaces/company_sales/analysis").json()
    assert analysis["summary"]["observed_sold_units"] == 9
    assert analysis["summary"]["currency"] == "KES"
    assert not (root / "artifacts/daily/latest.json").exists()


def test_analysis_api_preserves_zero_prefixed_and_na_like_identifiers(imports_api):
    client, _ = imports_api
    data = SALES.replace(",A,X,", ",NA,001,")
    job = submit(client, upload(client, data))
    assert job["status"] == "completed"
    rows = client.get("/v1/data/workspaces/company_sales/tables/product_sales").json()["records"]
    assert rows[0]["Store_ID"] == "NA" and rows[0]["Product_ID"] == "001"


def test_conflict_requires_correction_and_preserves_prior_versions(imports_api):
    client, root = imports_api
    first = submit(client, upload(client, SALES))
    original, manifest = current_history(root, "company_sales")
    corrected = SALES.replace("5,500", "5,450")
    identifier = upload(client, corrected)
    rejected = submit(client, identifier)
    assert rejected["status"] == "rejected"
    assert current_history(root, "company_sales")[0] == original
    accepted = submit(
        client,
        identifier,
        mode="correct",
        reason="Invoice discount correction",
        expected_version=manifest["version"],
    )
    assert accepted["status"] == "completed", accepted
    assert accepted["result"]["changes"]["corrected_rows"] == 1
    assert pd.read_parquet(original).Revenue.iloc[0] == 500
    latest, new_manifest = current_history(root, "company_sales")
    assert pd.read_parquet(latest).Revenue.iloc[0] == 450
    assert new_manifest["parent_version"] == first["result"]["version"]
    assert new_manifest["correction_reason"] == "Invoice discount correction"
    stale = submit(
        client,
        upload(client, SALES.replace("5,500", "5,425")),
        mode="correct",
        reason="Stale change",
        expected_version=manifest["version"],
    )
    assert stale["status"] == "rejected" and "History changed" in stale["error"]["message"]


@pytest.mark.parametrize(
    "bad",
    [
        SALES.replace("5,500", "-5,500"),
        SALES.replace("2025-09-01", "01/09/2025"),
        SALES.replace("5,500", ",500"),
        SALES + "001,2025-09-01,A,X,99,500\n",
    ],
)
def test_invalid_batch_never_creates_history(imports_api, bad):
    client, root = imports_api
    job = submit(client, upload(client, bad))
    assert job["status"] == "rejected", job
    assert current_history(root, "company_sales") == (None, None)
    assert (root / "data/raw/uploads/quarantine" / f"{job['id']}.json").exists()


def test_returns_inventory_and_general_tables_have_distinct_semantics(imports_api):
    client, root = imports_api
    returns = SALES.rstrip() + "\n003,2025-09-02,A,X,1,100\n"
    frame = pd.read_csv(__import__("io").StringIO(returns), dtype={"Record_ID": str})
    frame["Event_Type"] = ["sale", "sale", "return"]
    job = submit(client, upload(client, frame.to_csv(index=False)))
    assert job["result"]["summary"]["observed_sold_units"] == 9
    assert job["result"]["summary"]["observed_returned_units"] == 1
    for kind, identifier, keys, text in [
        (
            "inventory_snapshots",
            "stock",
            [],
            "Date,Store_ID,Product_ID,On_Hand_Units\n2025-09-01,A,X,10\n2025-09-02,A,X,7\n",
        ),
        (
            "general_table",
            "ledger",
            ["Entry_ID"],
            "Entry_ID,Account,Amount,currency\n001,00101,-20,KES\n002,00102,10,USD\n",
        ),
    ]:
        profile = {
            "id": identifier,
            "name": identifier,
            "kind": kind,
            "currency": "MULTI" if kind == "general_table" else "KES",
            "unit": "units",
            "provenance_mode": "company",
            "source_system": "fixture",
            "keys": keys,
        }
        assert client.post("/v1/data/workspaces", json=profile).status_code == 201
        imported = submit(client, upload(client, text), workspace=identifier)
        assert imported["status"] == "completed", imported
    stock = client.get("/v1/data/workspaces/stock/analysis").json()["summary"]
    assert stock["latest_recorded_on_hand_units"] == 7
    source, _ = current_history(root, "ledger")
    ledger = pd.read_parquet(source)
    assert ledger.Account.tolist() == ["00101", "00102"]
    assert ledger.currency.tolist() == ["KES", "USD"]


def test_resume_after_committed_history_does_not_duplicate_or_roll_back(imports_api):
    client, root = imports_api
    identifier = upload(client, SALES)
    store = ImportStore(root)
    job, _ = store.create("company_sales", identifier, {"mode": "append"})
    source, _, _, version = publish_history(root, job)
    store.update(job["id"], "interrupted")
    retry, launch = store.create("company_sales", identifier, {"mode": "append"}, retry=True)
    assert launch
    execute_import(root, store, retry["id"])
    assert store.get(job["id"])["status"] == "completed"
    assert current_history(root, "company_sales")[0] == source
    assert store.get(job["id"])["result"]["version"] == version


def test_row_mapping_and_source_mismatch():
    profile = {
        "kind": "daily_sales",
        "currency": "KES",
        "unit": "units",
        "provenance_mode": "company",
    }
    frame = pd.DataFrame({"day": ["07/09/2025"], "shop": ["A"], "sku": ["001"], "qty": ["5"]})
    normalized, _ = normalize_import(
        frame,
        profile,
        {"Date": "day", "Store_ID": "shop", "Product_ID": "sku", "Sales_Units": "qty"},
        "%d/%m/%Y",
    )
    assert str(normalized.Date.iloc[0].date()) == "2025-09-07"
    normalized["currency"] = "USD"
    with pytest.raises(ImportProblem, match="currency differs"):
        normalize_import(normalized, profile)


@pytest.mark.parametrize("function", [normalize_import, align_history, analyze_history])
def test_import_notebook_source_parity(function):
    notebook = json.loads((ROOT / "notebooks/06_incremental_data_updates.ipynb").read_text())
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            definitions.extend(ast.parse("".join(cell["source"])).body)
    expected = next(
        node
        for node in definitions
        if isinstance(node, ast.FunctionDef) and node.name == function.__name__
    )
    assert ast.dump(ast.parse(inspect.getsource(function)).body[0]) == ast.dump(expected)


def test_partial_benchmark_updates_wait_then_run_the_real_pipeline(tmp_path, monkeypatch):
    import minto_fmcg.pipelines.imports as module

    pointer = ROOT / "artifacts/models/current.json"
    if not pointer.exists():
        pytest.skip("Requires the trained local benchmark")
    monkeypatch.setattr(module, "track_import", lambda *args: "integration-tracking")
    model = json.loads(pointer.read_text())
    source = pd.read_parquet(ROOT / "data/processed/supermarket_daily.parquet")
    prepared = tmp_path / "data/processed/supermarket_daily.parquet"
    prepared.parent.mkdir(parents=True)
    source.loc[source.Date.lt("2025-09-07")].to_parquet(prepared, index=False)
    for name in [
        "artifacts/models/current.json",
        "configs/operations_scenario.json",
        "reports/experiments/policy_calibration.json",
        "notebooks/05_daily_operating_workflow.ipynb",
    ]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    shutil.copytree(
        ROOT / "artifacts/models" / model["run_id"], tmp_path / "artifacts/models" / model["run_id"]
    )
    first = run_daily(tmp_path, prepared, "2025-09-06")
    with TestClient(create_app(tmp_path, api_key="integration")) as client:
        client.headers["Authorization"] = "Bearer integration"
        latest = source.loc[source.Date.eq("2025-09-07")]
        partial = submit(
            client, upload(client, latest.iloc[:200].to_csv(index=False)), workspace="supermarket"
        )
        assert partial["status"] == "completed", partial
        assert partial["result"]["automation"]["status"] == "waiting_for_data"
        assert client.get("/v1/ready").json()["run_key"] == first["run_key"]
        complete = submit(
            client, upload(client, latest.iloc[200:].to_csv(index=False)), workspace="supermarket"
        )
        assert complete["status"] == "completed", complete
        assert complete["result"]["automation"]["status"] == "published", complete
        ready = client.get("/v1/ready").json()
        assert ready["as_of"] == "2025-09-07" and ready["run_key"] != first["run_key"]
        history = client.get(
            "/v1/sales/history", params={"store_id": "STORE_01", "product_id": "PROD_001"}
        )
        assert history.status_code == 200 and history.json()["records"][-1]["Date"].startswith(
            "2025-09-07"
        )
        assert pd.read_parquet(prepared).Date.max() == pd.Timestamp("2025-09-06")
