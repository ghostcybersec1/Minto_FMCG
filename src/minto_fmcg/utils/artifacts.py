"""Notebook-derived utils/artifacts; edit the notebook first, then re-export."""

import hashlib
import json
from pathlib import Path


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_daily_snapshot(path):
    manifest = json.loads((path / "manifest.json").read_text())
    expected = {entry["path"] for entry in manifest["files"]}
    actual = {
        str(p.relative_to(path))
        for p in path.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    if actual != expected:
        raise ValueError("Daily output file set differs from manifest")
    for entry in manifest["files"]:
        file = (path / entry["path"]).resolve()
        if not file.is_relative_to(path.resolve()) or file_digest(file) != entry["sha256"]:
            raise ValueError("Daily output integrity failed")
    return manifest
