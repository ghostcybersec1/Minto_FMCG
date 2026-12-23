"""Durable job status and append-only review events for one local API worker.

The lightweight worker is not a distributed task queue. Requests and outcomes
survive restart; interrupted work can be retried explicitly.
"""

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from minto_fmcg.data.workspaces import current_history
from minto_fmcg.pipelines.daily import run_daily
from minto_fmcg.pipelines.locking import daily_writer


def timestamp():
    return datetime.now(UTC).isoformat()


class JobStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request_key TEXT NOT NULL UNIQUE,
                    as_of TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    result_json TEXT, error TEXT, attempts INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS review_events (
                    id TEXT PRIMARY KEY, run_key TEXT NOT NULL, review_id TEXT NOT NULL,
                    action TEXT NOT NULL, reviewer TEXT NOT NULL, reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    def connect(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def decode(row):
        if row is None:
            return None
        result = dict(row)
        if "result_json" in result:
            encoded = result.pop("result_json")
            result["result"] = json.loads(encoded) if encoded else None
        return result

    def recover(self):
        with self.connect() as con:
            con.execute(
                "UPDATE jobs SET status='interrupted',error=?,updated_at=? WHERE status IN ('queued','running')",
                ("API worker restarted; retry the request explicitly", timestamp()),
            )

    def get(self, identifier):
        with self.connect() as con:
            return self.decode(
                con.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
            )

    def create(self, request_key, as_of, retry_failed=False):
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute(
                "SELECT * FROM jobs WHERE request_key=?", (request_key,)
            ).fetchone()
            if existing is not None:
                launch = bool(retry_failed and existing["status"] in {"failed", "interrupted"})
                if launch:
                    con.execute(
                        "UPDATE jobs SET status='queued',error=NULL,result_json=NULL,attempts=attempts+1,updated_at=? WHERE id=?",
                        (timestamp(), existing["id"]),
                    )
                row = con.execute("SELECT * FROM jobs WHERE id=?", (existing["id"],)).fetchone()
                return self.decode(row), launch
            pending = con.execute(
                "SELECT count(*) FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            if pending >= 4:
                raise ValueError("Four daily jobs are already pending")
            identifier = str(uuid.uuid4())
            con.execute(
                "INSERT INTO jobs(id,request_key,as_of,status,created_at,updated_at) VALUES(?,?,?,'queued',?,?)",
                (identifier, request_key, as_of, timestamp(), timestamp()),
            )
            return self.decode(
                con.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
            ), True

    def update(self, identifier, status, result=None, error=None):
        with self.connect() as con:
            con.execute(
                "UPDATE jobs SET status=?,result_json=?,error=?,updated_at=? WHERE id=?",
                (status, json.dumps(result) if result else None, error, timestamp(), identifier),
            )

    def review(self, run_key, review_id, action, reviewer, reason):
        event = {
            "id": str(uuid.uuid4()),
            "run_key": run_key,
            "review_id": review_id,
            "action": action,
            "reviewer": reviewer,
            "reason": reason,
            "created_at": timestamp(),
        }
        with self.connect() as con:
            con.execute("INSERT INTO review_events VALUES(?,?,?,?,?,?,?)", tuple(event.values()))
        return event

    def reviews(self, run_key):
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT * FROM review_events WHERE run_key=? ORDER BY created_at", (run_key,)
                )
            ]


def execute_job(root: Path, store: JobStore, identifier: str, as_of: str):
    store.update(identifier, "running")
    try:
        with daily_writer(root):
            result = run_daily(root, current_history(root)[0], as_of)
        store.update(identifier, "succeeded", result=result)
    except (ValueError, FileNotFoundError) as exc:
        store.update(identifier, "failed", error=str(exc))
    except Exception as exc:
        # Persist a useful category without credentials, traceback paths or request internals.
        store.update(
            identifier, "failed", error=f"{type(exc).__name__}; inspect local pipeline logs"
        )
