"""Execute notebooks with isolated temporary IPC sockets and owned-kernel cleanup."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def execute_notebook(path: Path, working_directory: Path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    print("EXECUTING", path.name, flush=True)

    def started(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print("CELL", cell_index, cell.source.splitlines()[0][:90], flush=True)

    with tempfile.TemporaryDirectory(prefix="minto-kernel-") as runtime:
        manager = KernelManager(
            kernel_name="python3",
            transport="ipc",
            ip=str(Path(runtime) / "kernel"),
            connection_file=str(Path(runtime) / "connection.json"),
        )
        manager.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(
            notebook,
            km=manager,
            timeout=1800,
            resources={"metadata": {"path": str(working_directory)}},
            on_cell_start=started,
        )
        try:
            client.execute()
        finally:
            # A supplied KernelManager is owned by this runner, not NotebookClient.
            try:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
            finally:
                manager.cleanup_resources()
                nbformat.write(notebook, path)
    print("COMPLETED", path.name, flush=True)


def main():
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ.setdefault(variable, "4")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+", help="Notebook filenames under notebooks/")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for filename in args.notebooks:
        execute_notebook(root / "notebooks" / filename, root)


if __name__ == "__main__":
    main()
