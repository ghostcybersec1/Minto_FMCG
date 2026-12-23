"""Notebook execution must not leave Python workers or socket files behind."""

import importlib.util
import os
from contextlib import nullcontext
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError


@pytest.mark.parametrize("fails", [False, True])
def test_owned_kernel_and_socket_cleanup(tmp_path, fails):
    path = Path(__file__).resolve().parents[1] / "tools/run_notebooks.py"
    spec = importlib.util.spec_from_file_location("notebook_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    notebook_path = tmp_path / "smoke.ipynb"
    source = "import os\nprint(os.getpid())"
    if fails:
        source += "\nraise RuntimeError('notebook failure for cleanup verification')"
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    nbformat.write(notebook, notebook_path)
    context = pytest.raises(CellExecutionError) if fails else nullcontext()
    with context:
        runner.execute_notebook(notebook_path, tmp_path)
    executed = nbformat.read(notebook_path, as_version=4)
    kernel_pid = int(executed.cells[0].outputs[0].text.strip())
    with pytest.raises(ProcessLookupError):
        os.kill(kernel_pid, 0)
    assert not list(tmp_path.glob("kernel-ipc-*"))
    if fails:
        assert executed.cells[0].outputs[-1].output_type == "error"
