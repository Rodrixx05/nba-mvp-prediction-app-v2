"""Season-grouped train/validation splitting and leakage-free cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold  # type: ignore[import-untyped]

from nba_core.contracts.constants import HISTORICAL_MIN_SEASON, VAL_WINDOW_SEASONS
from nba_core.features.pipeline import filter_historical_cutoff


@dataclass(frozen=True)
class FoldResult:
    """Validation metrics and season membership for a single ``GroupKFold`` fold."""

    fold_index: int
    val_seasons: tuple[int, ...]
    train_size: int
    val_size: int
    r2_share: float
    rmse_share: float
    mae_share: float


@dataclass(frozen=True)
class CrossValidationResult:
    """Aggregated out-of-fold predictions and per-fold metrics."""

    oof_predictions: np.ndarray[Any, Any]
    fold_results: tuple[FoldResult, ...]
    mean_r2_share: float
    mean_rmse_share: float
    mean_mae_share: float


def split_train_val_seasons(
    df: pd.DataFrame,
    *,
    val_seasons_count: int = VAL_WINDOW_SEASONS,
    season_col: str = "season",
    min_season: int = HISTORICAL_MIN_SEASON,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Split dataset into train and a uniform trailing ``val_seasons_count`` closed-season window.

    Enforces ``season >= min_season`` (default 1982).
    """
    if val_seasons_count < 1:
        raise ValueError(f"val_seasons_count must be >= 1, got {val_seasons_count}")

    filtered = filter_historical_cutoff(df, min_season=min_season, season_col=season_col)
    unique_seasons = sorted(int(s) for s in filtered[season_col].dropna().unique())
    if len(unique_seasons) <= val_seasons_count:
        raise ValueError(
            f"Need more than {val_seasons_count} unique seasons >= {min_season} "
            f"to split train/val (found {len(unique_seasons)})"
        )

    val_seasons = unique_seasons[-val_seasons_count:]
    val_set = set(val_seasons)
    is_val = filtered[season_col].astype(int).isin(val_set)

    train_df = filtered.loc[~is_val].copy().reset_index(drop=True)
    val_df = filtered.loc[is_val].copy().reset_index(drop=True)
    return train_df, val_df, val_seasons


def cross_validate_by_season(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series[float] | np.ndarray[Any, Any],
    seasons: pd.Series[int] | np.ndarray[Any, Any],
    *,
    n_splits: int = 5,
) -> CrossValidationResult:
    """Run ``GroupKFold(groups=seasons)`` cloning ``pipeline`` on every fold."""
    seasons_arr = np.asarray(seasons, dtype=np.int64)
    y_arr = np.asarray(y, dtype="float64")
    unique_seasons = np.unique(seasons_arr)
    effective_splits = min(n_splits, len(unique_seasons))
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct seasons for GroupKFold (got {len(unique_seasons)})"
        )

    gkf = GroupKFold(n_splits=effective_splits)
    oof_preds = np.full(len(y_arr), np.nan, dtype="float64")
    fold_results: list[FoldResult] = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y_arr, groups=seasons_arr)):
        X_train = X.iloc[train_idx].copy()
        y_train = y_arr[train_idx]
        X_val = X.iloc[val_idx].copy()
        y_val = y_arr[val_idx]

        fold_model = clone(pipeline)
        fold_model.fit(X_train, y_train)
        raw_preds = np.asarray(fold_model.predict(X_val), dtype="float64")
        clipped_preds = np.clip(raw_preds, 0.0, 1.0)
        oof_preds[val_idx] = clipped_preds

        val_season_ids = tuple(sorted(int(s) for s in np.unique(seasons_arr[val_idx])))
        fold_results.append(
            FoldResult(
                fold_index=fold_idx,
                val_seasons=val_season_ids,
                train_size=len(train_idx),
                val_size=len(val_idx),
                r2_share=float(r2_score(y_val, clipped_preds)) if len(y_val) > 1 else 0.0,
                rmse_share=float(root_mean_squared_error(y_val, clipped_preds)),
                mae_share=float(mean_absolute_error(y_val, clipped_preds)),
            )
        )

    return CrossValidationResult(
        oof_predictions=oof_preds,
        fold_results=tuple(fold_results),
        mean_r2_share=float(np.mean([f.r2_share for f in fold_results])),
        mean_rmse_share=float(np.mean([f.rmse_share for f in fold_results])),
        mean_mae_share=float(np.mean([f.mae_share for f in fold_results])),
    )
