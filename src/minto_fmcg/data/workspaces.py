"""Immutable source histories, explicit workspace boundaries and atomic pointers."""

import json
import re
import tempfile
from pathlib import Path

import pandas as pd

from minto_fmcg.utils.artifacts import file_digest

BUILTIN = {
    "id": "supermarket",
    "name": "Supermarket research benchmark",
    "kind": "daily_operations",
    "currency": "USD",
    "unit": "units",
    "provenance_mode": "synthetic",
    "keys": [],
    "source_system": "supermarket-v4",
    "timezone": "UTC",
}


def workspace_directory(root, identifier):
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,49}", identifier):
        raise ValueError(
            "Workspace ID must start with a letter and contain only letters, digits, _ or -"
        )
    return Path(root) / "data/processed/workspaces" / identifier


def read_profile(root, identifier):
    directory = workspace_directory(root, identifier)
    if identifier == "supermarket":
        return dict(BUILTIN)
    return json.loads((directory / "profile.json").read_text())


def create_workspace(root, profile):
    directory = workspace_directory(root, profile["id"])
    if profile["id"] == "supermarket" or profile["kind"] == "daily_operations":
        raise ValueError(
            "The qualified benchmark workspace is reserved; company data need a separate workspace"
        )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "profile.json"
    if path.exists():
        if json.loads(path.read_text()) != profile:
            raise ValueError("Workspace already exists with another source contract")
        return profile
    with path.open("x") as stream:
        json.dump(profile, stream, indent=2)
    return profile


def list_workspaces(root):
    profiles = [dict(BUILTIN)]
    directory = Path(root) / "data/processed/workspaces"
    for path in sorted(directory.glob("*/profile.json")):
        profiles.append(json.loads(path.read_text()))
    for profile in profiles:
        pointer = workspace_directory(root, profile["id"]) / "current.json"
        profile["version"] = (
            json.loads(pointer.read_text())["version"] if pointer.exists() else None
        )
        if profile["version"]:
            manifest = json.loads(
                (pointer.parent / "versions" / profile["version"] / "manifest.json").read_text()
            )
            profile["import_defaults"] = {
                name: manifest.get(name) for name in ["mapping", "date_format", "sheet"]
            }
    return profiles


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=".pending-", delete=False
    ) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        temporary = Path(stream.name)
    temporary.replace(path)


def current_history(root, identifier="supermarket"):
    directory = workspace_directory(root, identifier)
    pointer = directory / "current.json"
    if not pointer.exists():
        if identifier == "supermarket":
            return Path(root) / "data/processed/supermarket_daily.parquet", None
        return None, None
    current = json.loads(pointer.read_text())
    version = directory / "versions" / current["version"]
    if not version.resolve().is_relative_to((directory / "versions").resolve()):
        raise ValueError("Invalid history version path")
    manifest = json.loads((version / "manifest.json").read_text())
    for entry in manifest["files"]:
        file = (version / entry["path"]).resolve()
        if not file.is_relative_to(version.resolve()) or file_digest(file) != entry["sha256"]:
            raise ValueError("Workspace history integrity failed")
    return version / "history.parquet", manifest


def workspace_analysis(root, identifier):
    source, manifest = current_history(root, identifier)
    if manifest is None:
        return {
            "workspace": read_profile(root, identifier),
            "status": "no_imports",
            "version": None,
            "message": "Upload a file to build versioned analysis. The benchmark remains available in the main views.",
        }
    path = source.parent
    return {
        "workspace": read_profile(root, identifier),
        "status": "ready",
        "version": manifest["version"],
        "lineage": manifest,
        "summary": json.loads((path / "analysis.json").read_text()),
        "tables": [p.stem for p in sorted(path.glob("*.csv"))],
    }


def analysis_table(root, identifier, table, limit=1000):
    source, manifest = current_history(root, identifier)
    if source is None or manifest is None:
        raise FileNotFoundError("Import a file first")
    allowed = {entry["path"] for entry in manifest["files"] if entry["path"].endswith(".csv")}
    if f"{table}.csv" not in allowed:
        raise ValueError("Unknown analysis table")
    identifiers = set(manifest["profile"].get("keys", [])) | {"Store_ID", "Product_ID", "Record_ID"}
    frame = pd.read_csv(
        source.parent / f"{table}.csv",
        dtype={name: str for name in identifiers},
        keep_default_na=False,
    )
    return {
        "version": manifest["version"],
        "total": len(frame),
        "records": json.loads(frame.head(limit).to_json(orient="records", date_format="iso")),
    }
