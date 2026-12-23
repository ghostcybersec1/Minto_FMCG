"""Notebook-derived models/baselines; edit the notebook first, then re-export."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


def croston_sba(values, alpha=0.1):
    values = np.asarray(values, dtype=float)
    nonzero = np.flatnonzero(values > 0)
    if len(nonzero) == 0:
        return 0.0
    first = int(nonzero[0])
    size = values[first]
    interval = float(first + 1)
    last = first
    for index in nonzero[1:]:
        size = alpha * values[index] + (1 - alpha) * size
        interval = alpha * (index - last) + (1 - alpha) * interval
        last = int(index)
    return float((1 - alpha / 2) * size / interval)


class BaselineRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, kind="mean_28"):
        self.kind = kind

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        column = {
            "mean_28": "mean_28",
            "seasonal_naive": "seasonal_naive",
            "croston_sba": "croston_sba",
        }[self.kind]
        return np.maximum(0, np.asarray(X[column], dtype=float))
