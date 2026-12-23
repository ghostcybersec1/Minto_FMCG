"""Notebook-derived models/tune; edit the notebook first, then re-export."""


def suggest_parameters(trial, family):
    common = {
        "n_estimators": trial.suggest_categorical("n_estimators", [150, 300, 450]),
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
    }
    if family == "lightgbm":
        return {
            **common,
            "num_leaves": trial.suggest_categorical("num_leaves", [15, 31, 63]),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 120),
            "objective": trial.suggest_categorical("objective", ["regression_l1", "poisson"]),
        }
    return {
        **common,
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 15),
        "subsample": trial.suggest_float("subsample", 0.75, 1.0),
        "objective": trial.suggest_categorical("objective", ["reg:squarederror", "count:poisson"]),
    }
