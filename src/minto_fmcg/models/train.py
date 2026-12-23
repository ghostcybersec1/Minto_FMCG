"""Notebook-derived models/train; edit the notebook first, then re-export."""

from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from minto_fmcg.features.build_features import CATEGORICAL, NUMERIC
from minto_fmcg.models.baselines import BaselineRegressor


def build_model(family, params):
    if family in ["mean_28", "seasonal_naive", "croston_sba"]:
        return BaselineRegressor(family)
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                CATEGORICAL,
            ),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ],
        sparse_threshold=1.0,
    )
    if family == "lightgbm":
        estimator = LGBMRegressor(
            random_state=42,
            n_jobs=4,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            **params,
        )
    elif family == "xgboost":
        estimator = XGBRegressor(
            random_state=42, n_jobs=4, tree_method="hist", max_bin=128, **params
        )
    else:
        raise ValueError(f"Unsupported model family: {family}")
    return Pipeline([("encode", encoder), ("model", estimator)])
