"""Information-boundary, notebook parity and model-artifact regressions."""

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from minto_fmcg.decision.inventory import build_decisions
from minto_fmcg.features.build_features import FEATURES, make_snapshot, make_training
from minto_fmcg.models.train import build_model
from minto_fmcg.models.tune import suggest_parameters
from minto_fmcg.pipelines.daily import run_daily
from minto_fmcg.serving.model import verify_model
from minto_fmcg.utils.artifacts import file_digest, verify_daily_snapshot

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def panel():
    path = ROOT / "data/processed/supermarket_daily.parquet"
    if not path.exists():
        pytest.skip("Local benchmark integration test; prepare the downloaded data first")
    frame = pd.read_parquet(path)
    return frame.loc[
        frame.Product_ID.isin(["PROD_001", "PROD_002"]) & frame.Store_ID.eq("STORE_01")
    ].copy()


def test_future_records_cannot_change_origin_features(panel):
    original = make_snapshot(panel, "2025-05-18")
    mutated = panel.copy()
    for column in [
        "Actual_Sales_Units",
        "Promotion_Active",
        "Closing_Inventory_Units",
        "Effective_Demand_Units",
    ]:
        mutated.loc[mutated.Date.gt("2025-05-18"), column] = 123456
    pd.testing.assert_frame_equal(original, make_snapshot(mutated, "2025-05-18"))


def test_training_labels_respect_cutoff_and_origin(panel):
    rows = make_training(panel, "2025-03-01")
    assert rows.target_date.max() <= pd.Timestamp("2025-03-01")
    assert (rows.target_date > rows.origin).all()
    assert not set(FEATURES) & {"y", "target_stockout", "Effective_Demand_Units"}


def test_missing_trading_date_fails_instead_of_becoming_zero(panel):
    broken = panel.loc[~panel.Date.eq("2025-05-10")]
    with pytest.raises(ValueError, match="28 observed"):
        make_snapshot(broken, "2025-05-18")


@pytest.mark.parametrize(
    "notebook,function",
    [
        ("03_forecasting_experiments.ipynb", make_snapshot),
        ("03_forecasting_experiments.ipynb", build_model),
        ("03_forecasting_experiments.ipynb", suggest_parameters),
        ("04_inventory_finance_and_capacity.ipynb", build_decisions),
        ("05_daily_operating_workflow.ipynb", run_daily),
    ],
)
def test_extracted_implementation_matches_notebook(notebook, function):
    data = json.loads((ROOT / "notebooks" / notebook).read_text())
    definitions = []
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            definitions.extend(ast.parse(source).body)
    expected = next(
        node
        for node in definitions
        if isinstance(node, ast.FunctionDef) and node.name == function.__name__
    )
    actual = ast.parse(inspect.getsource(function)).body[0]
    assert ast.dump(actual) == ast.dump(expected)


def test_model_corruption_is_rejected_before_deserialization(tmp_path):
    model = tmp_path / "artifacts/models/test/model"
    model.mkdir(parents=True)
    (model / "model.pkl").write_bytes(b"not executable model data")
    manifest = {
        "model_path": str(model.relative_to(tmp_path)),
        "features": FEATURES,
        "files": [{"path": "model.pkl", "sha256": "0" * 64}],
    }
    with pytest.raises(ValueError, match="integrity"):
        verify_model(tmp_path, manifest)


def test_published_report_corruption_is_detected(tmp_path):
    artifact = tmp_path / "management.json"
    artifact.write_text('{"value":1}')
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": [{"path": artifact.name, "sha256": file_digest(artifact)}]})
    )
    artifact.write_text('{"value":9}')
    with pytest.raises(ValueError, match="integrity"):
        verify_daily_snapshot(tmp_path)


def test_saved_model_predicts_nonnegative_finite_values(panel):
    pointer = ROOT / "artifacts/models/current.json"
    if not pointer.exists():
        pytest.skip("Train a local research model first")
    manifest = json.loads(pointer.read_text())
    model = verify_model(ROOT, manifest)
    snapshot = make_snapshot(panel, manifest["trained_through"])
    prediction = model.predict(snapshot[FEATURES])
    assert prediction.shape == (56,)
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()
