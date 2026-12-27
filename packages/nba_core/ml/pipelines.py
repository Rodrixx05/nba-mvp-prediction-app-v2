"""Training pipeline factories for active V2 MVP model families."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import lightgbm as lgb
import xgboost as xgb
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]

from nba_core.contracts.constants import ACTIVE_MODEL_FAMILIES, FEATURE_COLUMNS
from nba_core.features.transformers import AdjustCols, FeatureSelector
from nba_core.ml.resampling import ContenderRandomOverSampler

DEFAULT_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "LGBMV2": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 23,
        "verbose": -1,
    },
    "RFV2": {
        "n_estimators": 300,
        "max_depth": 15,
        "min_samples_leaf": 2,
        "random_state": 23,
        "n_jobs": -1,
    },
    "XGBV2": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        # Fixes legacy typo 'colsamples_bytree' that XGBoost silently ignored
        "colsample_bytree": 0.7,
        "random_state": 23,
        "objective": "reg:squarederror",
        "tree_method": "hist",
    },
}

MODEL_FAMILY_TO_FORMAT: dict[str, str] = {
    "LGBMV2": "txt",
    "RFV2": "skops",
    "XGBV2": "ubj",
}


def build_estimator(
    model_family: str,
    hyperparams: Mapping[str, Any] | None = None,
) -> Any:
    """Instantiate a base regressor for an active V2 model family."""
    if model_family not in ACTIVE_MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_family {model_family!r}; expected one of {ACTIVE_MODEL_FAMILIES}"
        )
    params = dict(DEFAULT_HYPERPARAMS[model_family])
    if hyperparams is not None:
        params.update(hyperparams)

    if model_family == "LGBMV2":
        return lgb.LGBMRegressor(**params)
    if model_family == "RFV2":
        return RandomForestRegressor(**params)
    return xgb.XGBRegressor(**params)


def build_training_pipeline(
    model_family: str,
    hyperparams: Mapping[str, Any] | None = None,
    *,
    sampling_strategy: float = 0.4,
    random_state: int = 23,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> ImbPipeline:
    """Build leakage-free ``imblearn.pipeline.Pipeline`` for ``GroupKFold(groups=season)``."""
    estimator = build_estimator(model_family, hyperparams=hyperparams)
    return ImbPipeline(
        steps=[
            ("adjust", AdjustCols()),
            ("select", FeatureSelector(feature_columns=feature_columns)),
            (
                "oversampler",
                ContenderRandomOverSampler(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state,
                ),
            ),
            ("estimator", estimator),
        ]
    )
