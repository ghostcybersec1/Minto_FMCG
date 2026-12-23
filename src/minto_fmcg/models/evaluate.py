"""Notebook-derived models/evaluate; edit the notebook first, then re-export."""

import numpy as np


def point_metrics(y, prediction):
    y = np.asarray(y, dtype=float)
    prediction = np.maximum(0, np.asarray(prediction, dtype=float))
    error = prediction - y
    denominator = np.abs(y).sum()
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.abs(error).sum() / denominator) if denominator else float("nan"),
        "bias": float(error.sum() / denominator) if denominator else float("nan"),
    }


def horizon_bucket(horizon):
    return np.select(
        [np.asarray(horizon) <= 7, np.asarray(horizon) <= 14], ["1_7", "8_14"], default="15_28"
    )
