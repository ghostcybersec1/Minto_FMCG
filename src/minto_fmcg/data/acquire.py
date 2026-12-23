"""Versioned downloads with atomic publication and local integrity manifests.

Credentials are handled by the official Kaggle CLI outside this repository.
Each source has one writer. Failed downloads never become a raw snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_catalog(root: Path) -> dict:
    return json.loads((root / "configs/sources.json").read_text())["sources"]


def safe_extract(archive: Path, target: Path) -> None:
    """Reject traversal, symlinks, duplicate entries and unexpectedly large archives."""
    with zipfile.ZipFile(archive) as zf:
        seen = set()
        if sum(x.file_size for x in zf.infolist()) > 8 * 1024**3:
            raise ValueError("Archive exceeds the 8 GiB extraction limit")
        for entry in zf.infolist():
            p = PurePosixPath(entry.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
                or p in seen
            ):
                raise ValueError("Unsafe or duplicate archive path")
            seen.add(p)
            if not (target / str(p)).resolve().is_relative_to(target.resolve()):
                raise ValueError("Archive path escapes destination")
        zf.extractall(target)


def verify_snapshot(path: Path, source: dict | None = None) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    if source is not None and manifest["source"] != source:
        raise ValueError("Catalog differs from snapshot; use a new version directory")
    expected = {entry["path"] for entry in manifest["files"]}
    actual = {
        p.relative_to(path).as_posix()
        for p in path.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    if actual != expected or not expected:
        raise ValueError("Snapshot file set differs from its manifest")
    for entry in manifest["files"]:
        p = path / entry["path"]
        if not p.resolve().is_relative_to(path.resolve()) or p.is_symlink():
            raise ValueError("Invalid manifest path")
        if p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
            raise ValueError(f"Snapshot integrity failed: {entry['path']}")
    return manifest


def snapshot_path(root: Path, name: str, source: dict) -> Path:
    version = source.get("revision") or f"v{source.get('version', 'competition')}"
    return root / "data/raw" / name / version


def fetch_source(root: Path, name: str, source: dict) -> dict:
    dest = snapshot_path(root, name, source)
    if dest.exists():
        manifest = verify_snapshot(dest, source)
        return {
            "source": name,
            "status": "verified_existing",
            "path": str(dest),
            "files": len(manifest["files"]),
        }
    staging = root / "data/.staging"
    staging.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=name + "-", dir=staging) as temp:
        work = Path(temp)
        payload = work / "payload"
        payload.mkdir()
        if source["provider"].startswith("kaggle"):
            cli = Path(sys.executable).parent / "kaggle"
            executable = str(cli) if cli.exists() else shutil.which("kaggle")
            if executable is None:
                raise RuntimeError("Install the project's Kaggle dependency")
            kind = "datasets" if source["provider"] == "kaggle_dataset" else "competitions"
            ref = source["ref"]
            if kind == "datasets":
                ref += f"/{source['version']}"
            download = work / "download"
            download.mkdir()
            result = subprocess.run(
                [executable, kind, "download", ref, "-p", str(download), "-q"],
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if result.returncode:
                # Do not persist CLI output: it may contain signed download URLs.
                output = result.stdout + result.stderr
                status = next(
                    (code for code in ("401", "403", "404", "429") if code in output), "unknown"
                )
                raise RuntimeError(
                    f"Kaggle download failed (HTTP {status}); check access, "
                    "credentials and competition rules on the source page"
                )
            files = list(download.iterdir())
            if not files:
                raise ValueError("Kaggle returned no files")
            for file in files:
                if zipfile.is_zipfile(file):
                    safe_extract(file, payload)
                else:
                    shutil.copy2(file, payload / file.name)
        else:
            with requests.Session() as session:
                session.mount(
                    "https://",
                    HTTPAdapter(
                        max_retries=Retry(
                            total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
                        )
                    ),
                )
                for rel, expected_hash in source["files"].items():
                    path = payload / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    url = (
                        f"https://huggingface.co/datasets/{source['ref']}/resolve/"
                        f"{source['revision']}/{rel}"
                    )
                    with session.get(url, stream=True, timeout=(15, 120)) as response:
                        response.raise_for_status()
                        with path.open("wb") as stream:
                            for chunk in response.iter_content(1024 * 1024):
                                stream.write(chunk)
                    if expected_hash and sha256(path) != expected_hash:
                        raise ValueError(f"Publisher checksum mismatch: {rel}")
        files = [
            {
                "path": p.relative_to(payload).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
            for p in sorted(payload.rglob("*"))
            if p.is_file()
        ]
        if not files:
            raise ValueError("Empty download")
        manifest = {
            "manifest_version": 1,
            "source_id": name,
            "source": source,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "files": files,
        }
        (payload / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify_snapshot(payload, source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload.rename(dest)
        return {"source": name, "status": "downloaded", "path": str(dest), "files": len(files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("sources", nargs="*", help="Source IDs; default: all in catalog")
    args = parser.parse_args()
    root = args.root.resolve()
    catalog = read_catalog(root)
    unknown = set(args.sources) - catalog.keys()
    if unknown:
        parser.error(f"Unknown sources: {sorted(unknown)}")
    results = []
    for name in args.sources or catalog:
        print(f"Fetching/verifying {name}", flush=True)
        try:
            result = fetch_source(root, name, catalog[name])
        except (
            OSError,
            ValueError,
            RuntimeError,
            requests.RequestException,
            subprocess.SubprocessError,
            zipfile.BadZipFile,
        ) as exc:
            # Never echo request exception URLs, tokens or Kaggle subprocess output.
            message = (
                str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
            )
            result = {"source": name, "status": "failed", "reason": message}
        results.append(result)
        print(json.dumps(result), flush=True)
    output = root / "reports/local"
    output.mkdir(parents=True, exist_ok=True)
    (output / "acquisition.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(r["status"] == "failed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
