"""API contracts against isolated snapshot/job stores; no company actions occur."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from minto_fmcg.app.main import create_app
from minto_fmcg.pipelines.jobs import JobStore, execute_job
from minto_fmcg.utils.artifacts import file_digest


@pytest.fixture
def workspace(tmp_path):
    output = tmp_path / "artifacts/daily"
    path = output / "2025-09-07" / ("a" * 20)
    path.mkdir(parents=True)
    forecasts = pd.DataFrame(
        {
            "Store_ID": ["STORE_01"] * 2,
            "Product_ID": ["PROD_001"] * 2,
            "Category": ["food"] * 2,
            "origin": pd.to_datetime(["2025-09-07"] * 2),
            "target_date": pd.to_datetime(["2025-09-08", "2025-09-09"]),
            "horizon": [1, 2],
            "prediction": [10.0, 12.0],
            "lower_80": [4.0, 5.0],
            "upper_80": [16.0, 19.0],
        }
    )
    forecasts.to_parquet(path / "forecasts.parquet", index=False)
    for name in ["operations", "finance", "production_scenario"]:
        pd.DataFrame({"Category": ["food"], "amount": [10.0]}).to_csv(
            path / f"{name}.csv", index=False
        )
    pd.DataFrame(
        {"review_id": ["b" * 16], "Store_ID": ["STORE_01"], "Product_ID": ["PROD_001"]}
    ).to_csv(path / "review_queue.csv", index=False)
    for name in ["management", "monitoring"]:
        (path / f"{name}.json").write_text(
            json.dumps({"as_of": "2025-09-07", "execution_enabled": False})
        )
    (path / "department_report.html").write_text("<h1>Historical replay</h1>")
    manifest = {
        "run_key": "a" * 20,
        "as_of": "2025-09-07",
        "model_run_id": "test-model",
        "mode": "historical_replay",
        "mlflow_run_id": "test-run",
        "files": [{"path": file.name, "sha256": file_digest(file)} for file in path.iterdir()],
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    (output / "latest.json").write_text(
        json.dumps({**manifest, "relative_path": str(path.relative_to(output))})
    )
    for relative in [
        "artifacts/models/current.json",
        "configs/operations_scenario.json",
        "reports/experiments/policy_calibration.json",
        "notebooks/05_daily_operating_workflow.ipynb",
    ]:
        file = tmp_path / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
    source = tmp_path / "data/processed/supermarket_daily.parquet"
    source.parent.mkdir(parents=True)
    forecasts.to_parquet(source, index=False)
    return tmp_path, path


@pytest.fixture
def client(workspace):
    root, _ = workspace
    with TestClient(create_app(root, api_key="test-secret")) as client:
        client.headers["Authorization"] = "Bearer test-secret"
        yield client


def test_bearer_key_protects_business_data(workspace):
    with TestClient(create_app(workspace[0], api_key="test-secret")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/forecasts").status_code == 401


def test_forecast_filter_and_pagination(client):
    response = client.get("/v1/forecasts", params={"store_id": "STORE_01", "limit": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2 and len(body["records"]) == 1
    assert body["records"][0]["prediction"] == 10
    assert body["metadata"]["mode"] == "historical_replay"
    assert client.get("/v1/forecasts?product_id=not-present").json()["total"] == 0


def test_invalid_date_window_and_unbounded_page_are_rejected(client):
    assert client.get("/v1/forecasts?start=2025-09-10&end=2025-09-01").status_code == 422
    assert client.get("/v1/forecasts?limit=1001").status_code == 422
    assert client.get("/v1/departments/not-a-department").status_code == 422


def test_department_reports_and_readiness(client):
    assert client.get("/v1/ready").status_code == 200
    assert client.get("/v1/departments/finance").json()["records"][0]["amount"] == 10
    assert client.get("/v1/departments/management").json()["data"]["execution_enabled"] is False
    assert "Historical replay" in client.get("/v1/reports/latest").text


def test_corrupt_snapshot_is_not_served(client, workspace):
    (workspace[1] / "finance.csv").write_text("broken")
    assert client.get("/v1/ready").status_code == 409


def test_daily_requests_are_deduplicated(client, monkeypatch):
    import minto_fmcg.app.main as app_module

    calls = []

    def complete(root, store, identifier, as_of):
        calls.append(identifier)
        store.update(identifier, "succeeded", result={"status": "verified_existing"})

    monkeypatch.setattr(app_module, "execute_job", complete)
    first = client.post("/v1/runs/daily", json={"as_of": "2025-09-07"})
    assert first.status_code == 202
    identifier = first.json()["id"]
    assert client.get(f"/v1/runs/{identifier}").json()["status"] == "succeeded"
    second = client.post("/v1/runs/daily", json={"as_of": "2025-09-07"})
    assert second.json()["id"] == identifier
    assert calls == [identifier]


def test_failed_job_preserves_previous_published_snapshot(workspace, monkeypatch):
    import minto_fmcg.pipelines.jobs as jobs_module

    root, _ = workspace
    store = JobStore(root / "artifacts/jobs.sqlite")
    job, _ = store.create("request-one", "2025-09-07")
    original = (root / "artifacts/daily/latest.json").read_bytes()

    def broken(*args, **kwargs):
        raise ValueError("stock reconciliation failed")

    monkeypatch.setattr(jobs_module, "run_daily", broken)
    execute_job(root, store, job["id"], "2025-09-07")
    assert store.get(job["id"])["status"] == "failed"
    assert (root / "artifacts/daily/latest.json").read_bytes() == original
    same, retry = store.create("request-one", "2025-09-07", retry_failed=True)
    assert retry and same["attempts"] == 2


def test_review_events_are_recorded_without_executing_orders(client):
    body = {
        "run_key": "a" * 20,
        "review_id": "b" * 16,
        "action": "acknowledged",
        "reviewer": "test planner",
        "reason": "Inspect supplier availability",
    }
    response = client.post("/v1/reviews/events", json=body)
    assert response.status_code == 201
    assert response.json()["execution_enabled"] is False
    assert len(client.get("/v1/reviews/events").json()["events"]) == 1
    body["run_key"] = "c" * 20
    assert client.post("/v1/reviews/events", json=body).status_code == 409


def test_job_status_survives_store_reopen_and_marks_interruption(tmp_path):
    path = tmp_path / "jobs.sqlite"
    first = JobStore(path)
    job, _ = first.create("key", "2025-09-07")
    first.update(job["id"], "running")
    second = JobStore(path)
    second.recover()
    assert second.get(job["id"])["status"] == "interrupted"


def test_history_uses_published_input_and_stops_at_cutoff(client, workspace):
    root, published = workspace
    source = root / "data/processed/supermarket_daily.parquet"
    rows = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-09-06", "2025-09-07", "2025-09-08"]),
            "Store_ID": ["STORE_01"] * 3,
            "Product_ID": ["PROD_001"] * 3,
            "Product_Name": ["Apples"] * 3,
            "Category": ["food"] * 3,
            "Actual_Sales_Units": [10, 12, 999],
            "Sales_Revenue_USD": [20, 24, 1998],
            "Closing_Inventory_Units": [30, 18, 0],
            "Units_Wasted": [0, 0, 0],
            "Waste_Financial_Loss_USD": [0, 0, 0],
            "Out_Of_Stock_Flag": [0, 0, 1],
        }
    )
    rows.to_parquet(source, index=False)
    path = published / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["input_sha256"] = file_digest(source)
    path.write_text(json.dumps(manifest))
    params = {"store_id": "STORE_01", "product_id": "PROD_001", "days": 2}
    response = client.get("/v1/sales/history", params=params)
    assert response.status_code == 200
    assert [row["Actual_Sales_Units"] for row in response.json()["records"]] == [10, 12]
    assert client.get("/v1/sales/history", params={**params, "days": 251}).status_code == 422
    rows.loc[0, "Actual_Sales_Units"] = 9999
    rows.to_parquet(source, index=False)
    assert client.get("/v1/sales/history", params=params).status_code == 409
