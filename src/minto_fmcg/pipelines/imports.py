"""Durable import jobs, immutable versions and automatic post-import execution."""

import hashlib
import json
import logging
import sqlite3
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pandas as pd

from minto_fmcg.data.ingestion import (
    ImportProblem,
    align_history,
    analyze_history,
    normalize_import,
    read_import_file,
)
from minto_fmcg.data.workspaces import (
    atomic_json,
    current_history,
    read_profile,
    workspace_directory,
)
from minto_fmcg.pipelines.daily import run_daily
from minto_fmcg.pipelines.locking import daily_writer
from minto_fmcg.utils.artifacts import file_digest


def now():
    return datetime.now(UTC).isoformat()


class ImportStore:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "artifacts/imports.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript("""PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS imports (
              id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL, workspace TEXT NOT NULL,
              options TEXT NOT NULL, upload TEXT NOT NULL, status TEXT NOT NULL,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              attempts INTEGER NOT NULL DEFAULT 1, result TEXT, error TEXT);
            """)

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def decode(row):
        if row is None:
            return None
        result = dict(row)
        for field in ["options", "result", "error"]:
            result[field] = json.loads(result[field]) if result[field] else None
        return result

    def get(self, identifier):
        with self.connect() as connection:
            return self.decode(
                connection.execute("SELECT * FROM imports WHERE id=?", (identifier,)).fetchone()
            )

    def list(self, workspace):
        with self.connect() as connection:
            return [
                self.decode(row)
                for row in connection.execute(
                    "SELECT * FROM imports WHERE workspace=? ORDER BY created_at DESC LIMIT 30",
                    (workspace,),
                )
            ]

    def create(self, workspace, upload, options, retry=False):
        read_profile(self.root, workspace)
        request_key = hashlib.sha256(
            json.dumps(
                {"workspace": workspace, "upload": upload, "options": options}, sort_keys=True
            ).encode()
        ).hexdigest()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM imports WHERE request_key=?", (request_key,)
            ).fetchone()
            if existing:
                launch = retry and existing["status"] in {"rejected", "failed", "interrupted"}
                if launch:
                    connection.execute(
                        "UPDATE imports SET status='queued',attempts=attempts+1,error=NULL,updated_at=? WHERE id=?",
                        (now(), existing["id"]),
                    )
                return self.decode(
                    connection.execute(
                        "SELECT * FROM imports WHERE id=?", (existing["id"],)
                    ).fetchone()
                ), launch
            if (
                connection.execute(
                    "SELECT count(*) FROM imports WHERE status IN ('queued','running')"
                ).fetchone()[0]
                >= 4
            ):
                raise ValueError("Four imports are already pending")
            identifier = str(uuid.uuid4())
            connection.execute(
                "INSERT INTO imports(id,request_key,workspace,options,upload,status,created_at,updated_at) VALUES(?,?,?,?,?,'queued',?,?)",
                (identifier, request_key, workspace, json.dumps(options), upload, now(), now()),
            )
            return self.decode(
                connection.execute("SELECT * FROM imports WHERE id=?", (identifier,)).fetchone()
            ), True

    def update(self, identifier, status, result=None, error=None):
        with self.connect() as connection:
            connection.execute(
                "UPDATE imports SET status=?,result=?,error=?,updated_at=? WHERE id=?",
                (
                    status,
                    json.dumps(result) if result else None,
                    json.dumps(error) if error else None,
                    now(),
                    identifier,
                ),
            )

    def recover(self):
        with self.connect() as connection:
            connection.execute(
                "UPDATE imports SET status='interrupted',error=?,updated_at=? WHERE status IN ('queued','running')",
                (json.dumps({"message": "Service restarted; retry the import explicitly"}), now()),
            )


def upload_path(root, identifier):
    import re

    if not re.fullmatch(r"[a-f0-9]{64}\.(csv|xlsx|parquet)", identifier):
        raise ValueError("Invalid upload identifier")
    path = Path(root) / "data/raw/uploads" / identifier
    if file_digest(path) != identifier.split(".")[0]:
        raise ValueError("Raw upload integrity failed")
    return path


def save_upload(root, filename, content):
    from minto_fmcg.data.ingestion import IMPORT_MAX_BYTES

    suffix = Path(filename).suffix.lower()
    if (
        suffix not in {".csv", ".xlsx", ".parquet"}
        or not content
        or len(content) > IMPORT_MAX_BYTES
    ):
        raise ValueError("Provide a nonempty CSV, XLSX or Parquet file no larger than 64 MiB")
    digest = hashlib.sha256(content).hexdigest()
    identifier = digest + suffix
    path = Path(root) / "data/raw/uploads" / identifier
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if file_digest(path) != digest:
            raise ValueError("Existing raw upload failed integrity verification")
    metadata = path.with_suffix(path.suffix + ".json")
    if not metadata.exists():
        atomic_json(
            metadata,
            {
                "sha256": digest,
                "filename": Path(filename).name,
                "bytes": len(content),
                "received_at": now(),
                "origin": "user_upload",
                "license": "not_asserted_by_application",
            },
        )
    return identifier


def publish_history(root, job):
    root = Path(root)
    profile = read_profile(root, job["workspace"])
    options = job["options"]
    raw = upload_path(root, job["upload"])
    incoming, normalizations = normalize_import(
        read_import_file(raw, options.get("sheet", 0)),
        profile,
        options.get("mapping"),
        options.get("date_format", "%Y-%m-%d"),
    )
    source, parent = current_history(root, profile["id"])
    base = pd.read_parquet(source) if source else pd.DataFrame()
    parent_id = parent["version"] if parent else ("bootstrap" if source else None)
    if parent and parent.get("import_id") == job["id"]:
        return (
            source,
            json.loads((source.parent / "analysis.json").read_text()),
            parent["changes"],
            parent["version"],
        )
    if options.get("mode") == "correct" and options.get("expected_version", parent_id) != parent_id:
        raise ImportProblem(
            "History changed since preview. Refresh the workspace before submitting this correction or append."
        )
    if not base.empty:
        base, _ = normalize_import(base, profile)
    merged, changes = align_history(
        base, incoming, profile, options.get("mode", "append"), options.get("reason", "")
    )
    summary, tables = analyze_history(merged, profile)
    if parent and not changes["new_rows"] and not changes["corrected_rows"]:
        changes["unchanged_history"] = True
        return source, summary, changes, parent["version"]
    directory = workspace_directory(root, profile["id"])
    source_digest = file_digest(source) if source else None
    logic_digest = file_digest(Path(__file__).parents[1] / "data/ingestion.py")
    version = hashlib.sha256(
        json.dumps(
            {
                "parent": parent_id,
                "source_digest": source_digest,
                "logic_digest": logic_digest,
                "upload": job["upload"],
                "options": options,
                "profile": profile,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:24]
    destination = directory / "versions" / version
    lineage = {
        "version": version,
        "parent_version": parent_id,
        "workspace": profile["id"],
        "profile": profile,
        "import_id": job["id"],
        "source_upload": job["upload"],
        "accepted_at": now(),
        "mapping": options.get("mapping", {}),
        "date_format": options.get("date_format", "%Y-%m-%d"),
        "sheet": options.get("sheet", 0),
        "logic_sha256": logic_digest,
        "correction_reason": options.get("reason", ""),
        "normalizations": normalizations,
        "changes": changes,
        "source_history_sha256": source_digest,
        "availability_note": "New and corrected records became available at this import; previous versions remain unchanged.",
    }
    directory.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".import-", dir=directory) as temporary:
            staged = Path(temporary) / "payload"
            staged.mkdir()
            merged.to_parquet(staged / "history.parquet", index=False)
            (staged / "analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            for name, frame in tables.items():
                frame.to_csv(staged / f"{name}.csv", index=False)
            lineage["files"] = [
                {"path": p.name, "sha256": file_digest(p)} for p in sorted(staged.iterdir())
            ]
            (staged / "manifest.json").write_text(json.dumps(lineage, indent=2, allow_nan=False))
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(destination)
    stored_manifest = json.loads((destination / "manifest.json").read_text())
    for entry in stored_manifest["files"]:
        file = (destination / entry["path"]).resolve()
        if not file.is_relative_to(destination.resolve()) or file_digest(file) != entry["sha256"]:
            raise ValueError(
                "Candidate history failed integrity checks; the previous pointer was retained"
            )
    atomic_json(directory / "current.json", {"version": version})
    current_history(root, profile["id"])
    return destination / "history.parquet", summary, changes, version


def refresh_after_import(root, job, path, summary, changes):
    if changes.get("unchanged_history"):
        return {
            "status": "unchanged",
            "message": "Identical records were recognized; no history or publication was duplicated.",
        }
    if job["workspace"] != "supermarket":
        return {
            "status": "analysis_updated",
            "forecast_status": "qualification_required",
            "message": "Analysis is current. This source has no qualified forecasting model; the supermarket model is not applied to company data.",
        }
    as_of = summary.get("complete_through")
    if as_of is None:
        return {
            "status": "waiting_for_data",
            "message": "Calendar gaps remain. Complete observations are required; missing sales were not replaced with zero.",
        }
    model = json.loads((Path(root) / "artifacts/models/current.json").read_text())
    correction = changes.get("earliest_corrected_date")
    if correction and correction <= model["trained_through"]:
        return {
            "status": "model_review_required",
            "message": "A correction changed training-period history. Requalification is required before refreshing this model.",
        }
    pointer = Path(root) / "artifacts/daily/latest.json"
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    if previous and as_of < previous["as_of"]:
        return {
            "status": "waiting_for_data",
            "message": "The complete source date is older than the current publication; the publication was preserved.",
        }
    if (
        previous
        and as_of == previous["as_of"]
        and summary["latest_date"] > as_of
        and not changes["corrected_rows"]
    ):
        return {
            "status": "waiting_for_data",
            "message": "Partial newer dates were retained. Upload the remaining observations to advance the daily publication.",
        }
    try:
        result = run_daily(root, path, as_of)
        return {"status": "published", "as_of": as_of, **result}
    except (ValueError, FileNotFoundError) as exc:
        return {"status": "model_or_data_review_required", "message": str(exc)}


def track_import(root, job, result):
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{Path(root) / 'mlruns/mlflow.db'}")
    name = "minto-data-imports"
    experiment = client.get_experiment_by_name(name)
    identifier = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            name, artifact_location=(Path(root) / "mlruns/artifacts" / name).as_uri()
        )
    )
    run = client.create_run(
        identifier,
        tags={"workspace": job["workspace"], "upload": job["upload"], "import_id": job["id"]},
    )
    for key, value in result["changes"].items():
        if isinstance(value, (int, float)):
            client.log_metric(run.info.run_id, key, value)
    client.log_param(run.info.run_id, "history_version", result["version"])
    client.set_terminated(run.info.run_id)
    return run.info.run_id


def execute_import(root, store, identifier):
    store.update(identifier, "running")
    job = store.get(identifier)
    try:
        with daily_writer(Path(root)):
            path, summary, changes, version = publish_history(root, job)
            result = {"version": version, "changes": changes, "summary": summary}
            try:
                result["automation"] = refresh_after_import(root, job, path, summary, changes)
            except Exception as exc:
                result["automation"] = {
                    "status": "failed",
                    "message": f"{type(exc).__name__}: analysis was committed; the prior daily publication remains available.",
                }
            try:
                result["mlflow_run_id"] = track_import(root, job, result)
            except Exception as exc:
                result["tracking_warning"] = (
                    f"{type(exc).__name__}: import is recorded locally; MLflow tracking needs attention"
                )
            store.update(identifier, "completed", result=result)
    except ImportProblem as exc:
        error = {"message": str(exc), "details": exc.details}
        atomic_json(Path(root) / "data/raw/uploads/quarantine" / f"{identifier}.json", error)
        store.update(identifier, "rejected", error=error)
    except (ValueError, FileNotFoundError) as exc:
        store.update(identifier, "rejected", error={"message": str(exc), "details": []})
    except Exception as exc:
        logging.getLogger(__name__).exception("Import job failed: %s", identifier)
        store.update(
            identifier,
            "failed",
            error={
                "message": f"{type(exc).__name__}; inspect the local import service logs",
                "details": [],
            },
        )
