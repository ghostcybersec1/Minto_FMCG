"""Single-writer coordination for the local scheduler, API and CLI."""

import fcntl
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def daily_writer(root: Path):
    path = root / "artifacts" / ".daily-writer.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
