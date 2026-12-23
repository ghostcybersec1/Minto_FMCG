"""Notebook-derived monitoring/drift; edit the notebook first, then re-export."""

import numpy as np


def feature_drift(features, reference):
    results = {}
    for name, definition in reference["features"].items():
        values = features[name].to_numpy(dtype=float)
        counts = np.histogram(values, bins=[-np.inf, *definition["cuts"], np.inf])[0]
        actual = counts / counts.sum()
        expected = np.asarray(definition["proportions"])
        a = np.maximum(actual, 1e-6)
        e = np.maximum(expected, 1e-6)
        a = a / a.sum()
        e = e / e.sum()
        results[name] = {
            "psi": float(np.sum((a - e) * np.log(a / e))),
            "outside_training_range_rate": float(
                ((values < definition["minimum"]) | (values > definition["maximum"])).mean()
            ),
        }
    return results
