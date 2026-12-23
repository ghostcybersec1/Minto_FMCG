"""Local FastAPI serving for verified forecasts and department operating reports."""

import hashlib
import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from minto_fmcg.app.schemas import DailyRunRequest, ImportRequest, ReviewRequest, WorkspaceRequest
from minto_fmcg.data.ingestion import (
    IMPORT_KINDS,
    IMPORT_MAX_BYTES,
    IMPORT_OPTIONAL,
    ImportProblem,
    read_import_file,
)
from minto_fmcg.data.workspaces import (
    analysis_table,
    create_workspace,
    current_history,
    list_workspaces,
    workspace_analysis,
)
from minto_fmcg.pipelines.imports import ImportStore, execute_import, save_upload, upload_path
from minto_fmcg.pipelines.jobs import JobStore, execute_job
from minto_fmcg.serving.repository import SnapshotRepository
from minto_fmcg.utils.artifacts import file_digest


def create_app(root: Path | None = None, api_key: str | None = None) -> FastAPI:
    root = Path(root or os.environ.get("MINTO_ROOT", Path.cwd())).resolve()
    expected_key = os.environ.get("MINTO_API_KEY", "") if api_key is None else api_key
    repository = SnapshotRepository(root)
    jobs = JobStore(root / "artifacts/jobs.sqlite")
    imports = ImportStore(root)
    bearer = HTTPBearer(auto_error=False)

    @asynccontextmanager
    async def lifespan(app):
        jobs.recover()
        imports.recover()
        yield

    app = FastAPI(
        title="Minto FMCG Operations API",
        version="0.2.0",
        lifespan=lifespan,
        description="Forecasts, finance/operations views, scenario capacity allocation and daily jobs. Current data mode: historical synthetic replay; one local worker.",
    )
    app.state.root = root
    app.state.jobs = jobs
    app.state.imports = imports

    def authorize(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ):
        if expected_key:
            if credentials is None or not secrets.compare_digest(
                credentials.credentials, expected_key
            ):
                raise HTTPException(
                    401, "Valid bearer key required", headers={"WWW-Authenticate": "Bearer"}
                )
        elif request.client is None or request.client.host not in {
            "127.0.0.1",
            "::1",
            "testclient",
        }:
            raise HTTPException(403, "Unconfigured service permits local clients only")

    @app.exception_handler(FileNotFoundError)
    async def unavailable(request, exc):
        return JSONResponse(
            status_code=503,
            content={"detail": "Required model or complete daily snapshot is unavailable"},
        )

    @app.exception_handler(ValueError)
    async def invalid_snapshot(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ImportProblem)
    async def import_problem(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc), "issues": exc.details})

    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok", "mode": "historical_replay", "execution_enabled": False}

    router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])

    @router.get("/data/contracts", tags=["data updates"])
    def import_contracts():
        return {
            "required": IMPORT_KINDS,
            "optional": IMPORT_OPTIONAL,
            "max_bytes": IMPORT_MAX_BYTES,
            "formats": ["csv", "xlsx", "parquet"],
        }

    @router.get("/data/workspaces", tags=["data updates"])
    def data_workspaces():
        return {"workspaces": list_workspaces(root)}

    @router.post("/data/workspaces", status_code=201, tags=["data updates"])
    def new_workspace(body: WorkspaceRequest):
        return create_workspace(root, body.model_dump())

    @router.post("/data/uploads", status_code=201, tags=["data updates"])
    def inspect_upload(file: Annotated[UploadFile, File()], sheet: Annotated[str, Form()] = "0"):
        content = file.file.read(IMPORT_MAX_BYTES + 1)
        identifier = save_upload(root, file.filename or "upload", content)
        selected = int(sheet) if sheet.isdigit() else sheet
        frame = read_import_file(upload_path(root, identifier), selected)
        return {
            "upload_id": identifier,
            "filename": file.filename,
            "rows": len(frame),
            "columns": list(frame.columns),
            "sheet": selected,
            "preview": json.loads(frame.head(5).to_json(orient="records", date_format="iso")),
        }

    @router.post("/data/imports", status_code=202, tags=["data updates"])
    def submit_import(body: ImportRequest, background: BackgroundTasks):
        upload_path(root, body.upload_id)
        options = body.model_dump(
            exclude={"workspace", "upload_id", "retry_failed"}, exclude_none=True
        )
        job, launch = imports.create(body.workspace, body.upload_id, options, body.retry_failed)
        if launch:
            background.add_task(execute_import, root, imports, job["id"])
        return job

    @router.get("/data/imports/{identifier}", tags=["data updates"])
    def import_status(identifier: str):
        job = imports.get(identifier)
        if job is None:
            raise HTTPException(404, "Unknown import")
        return job

    @router.get("/data/workspaces/{identifier}/imports", tags=["data updates"])
    def import_history(identifier: str):
        return {"imports": imports.list(identifier)}

    @router.get("/data/workspaces/{identifier}/analysis", tags=["data updates"])
    def data_analysis(identifier: str):
        return workspace_analysis(root, identifier)

    @router.get("/data/workspaces/{identifier}/tables/{table}", tags=["data updates"])
    def data_table(identifier: str, table: str, limit: int = Query(1000, ge=1, le=10000)):
        return analysis_table(root, identifier, table, limit)

    @router.get("/ready", tags=["health"])
    def ready():
        _, manifest = repository.latest()
        return {"status": "ready", **repository.metadata(manifest)}

    @router.get("/forecasts", tags=["forecasts"])
    def forecasts(
        store_id: str | None = None,
        product_id: str | None = None,
        start: date | None = None,
        end: date | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=1000),
    ):
        if start and end and start > end:
            raise HTTPException(422, "start must not be after end")
        return repository.forecasts(store_id, product_id, start, end, offset, limit)

    @router.get("/departments/{department}", tags=["departments"])
    def departments(
        department: Literal[
            "operations", "finance", "production", "management", "monitoring", "reviews"
        ],
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=1000),
    ):
        return repository.department(department, offset, limit)

    @router.get("/reports/latest", tags=["departments"])
    def report():
        path, _ = repository.latest()
        return FileResponse(path / "department_report.html", media_type="text/html")

    @router.get("/sales/history", tags=["forecasts"])
    def sales_history(store_id: str, product_id: str, days: int = Query(56, ge=1, le=250)):
        return repository.sales_history(store_id, product_id, days)

    @router.get("/scenario", tags=["departments"])
    def assumptions():
        return repository.assumptions()

    @router.get("/models/current", tags=["models"])
    def model():
        manifest = json.loads((root / "artifacts/models/current.json").read_text())
        keys = [
            "run_id",
            "family",
            "registry_name",
            "registry_version",
            "registry_alias",
            "trained_through",
            "target",
            "scope",
            "features",
        ]
        return {key: manifest[key] for key in keys}

    @router.get("/models/metrics", tags=["models"])
    def metrics():
        return json.loads((root / "reports/experiments/experiment_summary.json").read_text())

    @router.post("/runs/daily", status_code=202, tags=["jobs"])
    def submit_daily(body: DailyRunRequest, background: BackgroundTasks):
        source = current_history(root)[0]
        inputs = [
            source,
            root / "artifacts/models/current.json",
            root / "configs/operations_scenario.json",
            root / "reports/experiments/policy_calibration.json",
            root / "notebooks/05_daily_operating_workflow.ipynb",
        ]
        digests = {str(path.relative_to(root)): file_digest(path) for path in inputs}
        digests.update(
            {
                str(path.relative_to(root)): file_digest(path)
                for path in sorted((root / "src/minto_fmcg").rglob("*.py"))
            }
        )
        request_key = hashlib.sha256(
            json.dumps({"as_of": str(body.as_of), "inputs": digests}, sort_keys=True).encode()
        ).hexdigest()
        job, launch = jobs.create(request_key, str(body.as_of), body.retry_failed)
        if launch:
            background.add_task(execute_job, root, jobs, job["id"], str(body.as_of))
        return job

    @router.get("/runs/{job_id}", tags=["jobs"])
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return job

    @router.post("/reviews/events", status_code=201, tags=["review workflow"])
    def review(body: ReviewRequest):
        path, manifest = repository.latest()
        if body.run_key != manifest["run_key"]:
            raise HTTPException(
                409, "Review refers to an older run; refresh the current recommendation"
            )
        queue = pd.read_csv(path / "review_queue.csv", dtype={"review_id": str})
        if body.review_id not in set(queue.review_id):
            raise HTTPException(404, "Unknown review item")
        event = jobs.review(body.run_key, body.review_id, body.action, body.reviewer, body.reason)
        return {**event, "execution_enabled": False}

    @router.get("/reviews/events", tags=["review workflow"])
    def review_events():
        _, manifest = repository.latest()
        return {"run_key": manifest["run_key"], "events": jobs.reviews(manifest["run_key"])}

    app.include_router(router)
    return app


app = create_app()
