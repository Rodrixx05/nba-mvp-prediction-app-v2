"""Historical cutoff helper and canonical preprocessing pipeline factory."""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from nba_core.contracts.constants import FEATURE_COLUMNS, HISTORICAL_MIN_SEASON
from nba_core.features.transformers import AdjustCols, FeatureSelector


def filter_historical_cutoff(
    df: pd.DataFrame,
    *,
    min_season: int = HISTORICAL_MIN_SEASON,
    season_col: str = "season",
) -> pd.DataFrame:
    """Filter dataset to ``season >= min_season`` (default 1982, eliminating GS=-10 sentinels)."""
    if season_col not in df.columns:
        raise ValueError(f"filter_historical_cutoff missing column {season_col!r}")
    seasons = pd.to_numeric(df[season_col], errors="coerce")
    return df.loc[seasons >= min_season].copy().reset_index(drop=True)


def build_preprocessing_pipeline(
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> Pipeline:
    """Build the pure inference/training preprocessing pipeline.

    Chains ``AdjustCols -> FeatureSelector``.
    """
    return Pipeline(
        steps=[
            ("adjust", AdjustCols()),
            ("select", FeatureSelector(feature_columns=feature_columns)),
        ]
    )
