"""Pure, non-mutating scikit-learn transformers for NBA MVP feature engineering."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin  # type: ignore[import-untyped]
from sklearn.utils.validation import check_is_fitted  # type: ignore[import-untyped]

from nba_core.contracts.constants import FEATURE_COLUMNS
from nba_core.scraping.exceptions import MissingRequiredFeaturesError

LOW_GAMES_ADJUSTMENTS: dict[str, float] = {
    "per": 5.0,
    "usg_pct": 0.05,
    "ws_per_48": 0.0,
    "bpm": -5.0,
    "obpm": -5.0,
}


class DropPlayersMultiTeams(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Vectorized multi-team deduplicator keyed by ``(player_id, season)``.

    Keeps the ``TOT`` aggregate row whenever a player appears with multiple teams
    in the same season. Never mutates the input DataFrame and never uses ``df.apply``.
    """

    def __init__(
        self,
        player_id_col: str = "player_id",
        season_col: str = "season",
        team_col: str = "team",
        tot_value: str = "TOT",
    ) -> None:
        self.player_id_col = player_id_col
        self.season_col = season_col
        self.team_col = team_col
        self.tot_value = tot_value

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Stateless fit; returns ``self``."""
        _ = (X, y)
        self.is_fitted_: bool = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a new DataFrame retaining ``TOT`` rows over individual team stints."""
        df = X.copy()
        required = {self.player_id_col, self.season_col, self.team_col}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"DropPlayersMultiTeams missing required columns: {missing}")

        is_tot = df[self.team_col].astype(str).str.upper() == self.tot_value.upper()
        tot_keys = (
            df.loc[is_tot, [self.player_id_col, self.season_col]]
            .drop_duplicates()
            .assign(_has_tot=True)
        )
        if tot_keys.empty:
            return df.reset_index(drop=True)

        merged = df.merge(
            tot_keys,
            on=[self.player_id_col, self.season_col],
            how="left",
        )
        keep_mask = is_tot.to_numpy() | merged["_has_tot"].isna().to_numpy()
        return df.loc[keep_mask].reset_index(drop=True)


class AdjustCols(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Leakage-free low-games rate stabilizer fixing legacy ``OBPM/BPM`` and skew bugs.

    Learns ``games_pct_q25_`` exclusively during ``fit()`` on the training fold and
    reuses that frozen threshold during ``transform()`` for validation and serving.
    """

    def __init__(
        self,
        games_pct_col: str = "games_pct",
        quantile: float = 0.25,
    ) -> None:
        self.games_pct_col = games_pct_col
        self.quantile = quantile

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Learn the lower-quantile threshold of ``games_pct`` solely from ``X``."""
        _ = y
        if not 0.0 < self.quantile < 1.0:
            raise ValueError(f"quantile must be strictly between 0 and 1, got {self.quantile}")
        if self.games_pct_col not in X.columns:
            raise ValueError(f"AdjustCols missing column {self.games_pct_col!r}")

        values = pd.to_numeric(X[self.games_pct_col], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"Column {self.games_pct_col!r} contains no valid numeric values")
        self.games_pct_q25_: float = float(
            np.quantile(values.to_numpy(dtype="float64"), self.quantile)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen ``games_pct_q25_`` penalties to a copy of ``X`` (never in-place)."""
        check_is_fitted(self, "games_pct_q25_")
        if self.games_pct_col not in X.columns:
            raise ValueError(f"AdjustCols missing column {self.games_pct_col!r}")

        result = X.copy()
        games_pct = pd.to_numeric(result[self.games_pct_col], errors="coerce")
        low_mask = games_pct < self.games_pct_q25_

        for col, penalty_value in LOW_GAMES_ADJUSTMENTS.items():
            if col in result.columns:
                result.loc[low_mask, col] = penalty_value
        return result


class FeatureSelector(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Validate and select the exact 22 canonical ML features in deterministic order."""

    def __init__(self, feature_columns: tuple[str, ...] = FEATURE_COLUMNS) -> None:
        self.feature_columns = feature_columns

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Verify all required feature columns exist in ``X``."""
        _ = y
        self._validate_columns(X)
        self.feature_columns_: tuple[str, ...] = tuple(self.feature_columns)
        self.n_features_in_: int = len(self.feature_columns_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a float64 copy containing only ``feature_columns`` in exact order."""
        self._validate_columns(X)
        selected = X.loc[:, list(self.feature_columns)].copy()
        for col in self.feature_columns:
            selected[col] = pd.to_numeric(selected[col], errors="coerce")
        return selected.astype("float64")

    def _validate_columns(self, X: pd.DataFrame) -> None:
        missing = [col for col in self.feature_columns if col not in X.columns]
        if missing:
            raise MissingRequiredFeaturesError(missing_columns=missing)
