"""Notebook-derived serving/model; edit the notebook first, then re-export."""

import mlflow.sklearn

from minto_fmcg.features.build_features import FEATURES
from minto_fmcg.utils.artifacts import file_digest


def verify_model(root, manifest):
    path = (root / manifest["model_path"]).resolve()
    if not path.is_relative_to((root / "artifacts/models").resolve()):
        raise ValueError("Model path outside project model archive")
    actual = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    expected = {entry["path"] for entry in manifest["files"]}
    if actual != expected:
        raise ValueError("Model file set differs from manifest")
    for entry in manifest["files"]:
        candidate = (path / entry["path"]).resolve()
        if not candidate.is_relative_to(path) or file_digest(candidate) != entry["sha256"]:
            raise ValueError("Model integrity check failed")
    if manifest["features"] != FEATURES:
        raise ValueError("Serving feature contract differs from model")
    return mlflow.sklearn.load_model(str(path))
