"""Exercise actual Streamlit forms against an isolated FastAPI workspace."""

import json
import shutil
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from minto_fmcg.app.client import OperationsClient, ServiceError
from minto_fmcg.app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    pointer = ROOT / "artifacts/daily/latest.json"
    if not pointer.exists():
        pytest.skip("Dashboard integration uses the locally prepared benchmark snapshot")
    latest = json.loads(pointer.read_text())
    relative = Path("artifacts/daily") / latest["relative_path"]
    shutil.copytree(ROOT / relative, tmp_path / relative)
    publication = json.loads((ROOT / relative / "manifest.json").read_text())
    if publication.get("input_path"):
        source = Path(publication["input_path"])
        (tmp_path / source).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / source, tmp_path / source)
    for name in [
        "artifacts/daily/latest.json",
        "artifacts/models/current.json",
        "reports/experiments/experiment_summary.json",
        "configs/operations_scenario.json",
        "reports/experiments/policy_calibration.json",
        "notebooks/05_daily_operating_workflow.ipynb",
        "data/processed/supermarket_daily.parquet",
    ]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    with TestClient(create_app(tmp_path, api_key="dashboard-test-key")) as api:

        def request(method, url, headers=None, params=None, json=None, **kwargs):
            assert headers == {"Authorization": "Bearer dashboard-test-key"}
            path = url.split("http://dashboard-test.invalid", 1)[1]
            return api.request(method, path, headers=headers, params=params, json=json)

        # httpx responses expose is_success; the real client uses requests.ok.
        class Response:
            def __init__(self, response):
                self.response = response
                self.ok = response.is_success
                self.status_code = response.status_code

            def json(self):
                return self.response.json()

        monkeypatch.setattr(requests, "request", lambda *a, **kw: Response(request(*a, **kw)))
        monkeypatch.setenv("MINTO_API_URL", "http://dashboard-test.invalid")
        monkeypatch.setenv("MINTO_API_KEY", "dashboard-test-key")
        app = AppTest.from_file(
            str(ROOT / "src/minto_fmcg/app/dashboard.py"), default_timeout=30
        ).run()
        yield app, api


def assert_rendered(app):
    assert not app.exception, [error.message for error in app.exception]
    assert not app.error, [error.value for error in app.error]


def test_all_department_views_and_filters(dashboard):
    app, _ = dashboard
    assert_rendered(app)
    original = app.metric[0].value
    app.selectbox(key="overview_store").set_value("STORE_01").run()
    assert_rendered(app)
    assert app.metric[0].value != original
    for page in [
        "Demand & movement",
        "Inventory & reviews",
        "Finance",
        "Production planning",
        "Model & data health",
        "Daily jobs",
    ]:
        app.sidebar.radio(key="workspace_page").set_value(page).run()
        assert_rendered(app)
        assert app.title[0].value == page
    app.sidebar.radio(key="workspace_page").set_value("Demand & movement").run()
    app.selectbox(key="demand_product").set_value("PROD_002").run()
    assert_rendered(app)
    assert len(app.get("plotly_chart")) == 2


def test_review_form_validation_and_recording(dashboard):
    app, api = dashboard
    app.sidebar.radio(key="workspace_page").set_value("Inventory & reviews").run()
    submit = next(button for button in app.button if button.label == "Record review")
    submit.click().run()
    assert app.error[0].value.startswith("Enter a reviewer")
    next(widget for widget in app.text_input if widget.label == "Reviewer name").set_value(
        "Test planner"
    )
    app.text_area[0].set_value("Confirm supplier delivery date")
    next(button for button in app.button if button.label == "Record review").click().run()
    assert_rendered(app)
    events = api.get(
        "/v1/reviews/events", headers={"Authorization": "Bearer dashboard-test-key"}
    ).json()["events"]
    assert len(events) == 1 and events[0]["reviewer"] == "Test planner"
    assert events[0]["action"] == "needs_information"


def test_job_submission_uses_persistent_service_status(dashboard, monkeypatch):
    import minto_fmcg.app.main as app_module

    def complete(root, store, identifier, as_of):
        store.update(
            identifier, "succeeded", result={"status": "verified_existing", "run_key": "a" * 20}
        )

    monkeypatch.setattr(app_module, "execute_job", complete)
    app, _ = dashboard
    app.sidebar.radio(key="workspace_page").set_value("Daily jobs").run()
    next(button for button in app.button if button.label == "Run daily pipeline").click().run()
    assert_rendered(app)
    assert any("Completed" in message.value for message in app.success)
    identifier = app.text_input(key="daily_job_id").value
    next(button for button in app.button if button.label == "Run daily pipeline").click().run()
    assert_rendered(app)
    assert app.text_input(key="daily_job_id").value == identifier


def test_unavailable_service_has_clear_empty_state(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("test outage")

    monkeypatch.setattr(requests, "request", unavailable)
    app = AppTest.from_file(str(ROOT / "src/minto_fmcg/app/dashboard.py"), default_timeout=30).run()
    assert not app.exception
    assert "unavailable" in app.error[0].value
    assert not app.metric


def test_pagination_rejects_mixed_publications(monkeypatch):
    client = OperationsClient("http://unused.invalid")
    pages = iter(
        [
            {"metadata": {"run_key": "first"}, "total": 2, "records": [{"id": 1}]},
            {"metadata": {"run_key": "second"}, "total": 2, "records": [{"id": 2}]},
        ]
    )
    monkeypatch.setattr(client, "get", lambda *args, **kwargs: next(pages))
    with pytest.raises(ServiceError, match="newer daily snapshot"):
        client.table("/v1/forecasts", "first")


def test_data_hub_displays_an_imported_source_without_mixing_benchmark(dashboard, monkeypatch):
    import minto_fmcg.pipelines.imports as import_module

    monkeypatch.setattr(import_module, "track_import", lambda *args: "dashboard-import-test")
    app, api = dashboard
    headers = {"Authorization": "Bearer dashboard-test-key"}
    profile = {
        "id": "upload_fixture",
        "name": "Isolated upload fixture",
        "kind": "daily_sales",
        "currency": "KES",
        "unit": "units",
        "source_system": "test CSV",
        "provenance_mode": "synthetic",
    }
    assert api.post("/v1/data/workspaces", headers=headers, json=profile).status_code == 201
    content = b"Date,Store_ID,Product_ID,Sales_Units,Revenue\n2025-09-01,A,X,5,500\n2025-09-02,A,X,4,400\n"
    upload = api.post(
        "/v1/data/uploads", headers=headers, files={"file": ("sales.csv", content)}
    ).json()
    accepted = api.post(
        "/v1/data/imports",
        headers=headers,
        json={"workspace": "upload_fixture", "upload_id": upload["upload_id"]},
    )
    assert accepted.status_code == 202
    app.sidebar.radio(key="workspace_page").set_value("Data & uploads").run()
    assert_rendered(app)
    app.selectbox(key="data_workspace").set_value("upload_fixture").run()
    assert_rendered(app)
    assert next(metric for metric in app.metric if metric.label == "Historical rows").value == "2"
    assert any("requires a model qualified" in info.value for info in app.info)
    assert not any(metric.label == "Inventory value · USD" for metric in app.metric)
