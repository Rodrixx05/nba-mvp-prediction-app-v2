"""Leakage-free contender oversampler compatible with continuous regression targets."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd
from imblearn.base import BaseSampler
from imblearn.over_sampling import RandomOverSampler


class ContenderRandomOverSampler(BaseSampler):  # type: ignore[misc]
    """Oversample MVP contenders (``share > 0``) while keeping continuous regression target ``y``.

    Designed to live inside ``imblearn.pipeline.Pipeline`` so resampling runs strictly
    during ``fit()`` on each ``GroupKFold(groups=season)`` training fold and never touches
    validation or serving data.
    """

    _sampling_type = "over-sampling"

    def __init__(
        self,
        sampling_strategy: float = 0.4,
        random_state: int | None = 23,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state

    def fit(self, X: pd.DataFrame | np.ndarray[Any, Any], y: Any = None) -> Self:
        """Record basic fit state without mutating or leaking validation samples."""
        _ = (X, y)
        self.sample_indices_: np.ndarray[Any, Any] = np.array([], dtype=np.int64)
        return self

    def _fit_resample(
        self,
        X: pd.DataFrame | np.ndarray[Any, Any],
        y: Any,
    ) -> tuple[pd.DataFrame | np.ndarray[Any, Any], Any]:
        return self.fit_resample(X, y)

    def fit_resample(
        self,
        X: pd.DataFrame | np.ndarray[Any, Any],
        y: Any,
    ) -> tuple[pd.DataFrame | np.ndarray[Any, Any], Any]:
        """Resample rows by binarized ``(y > 0)`` while preserving continuous target values."""
        if y is None:
            raise ValueError("ContenderRandomOverSampler requires target y during fit_resample")

        y_arr = np.asarray(y, dtype="float64")
        n_samples = len(y_arr)
        if len(X) != n_samples:
            raise ValueError(f"X and y length mismatch: {len(X)} != {n_samples}")

        if n_samples == 0:
            self.sample_indices_ = np.array([], dtype=np.int64)
            return self._slice_pair(X, y, self.sample_indices_)

        y_binary = (y_arr > 0.0).astype(np.int64)
        n_pos = int((y_binary == 1).sum())
        n_neg = int((y_binary == 0).sum())

        # Gracefully skip resampling if fold has a single class or already meets ratio
        if n_pos == 0 or n_neg == 0 or (n_pos / n_neg) >= float(self.sampling_strategy):
            self.sample_indices_ = np.arange(n_samples, dtype=np.int64)
            return self._slice_pair(X, y, self.sample_indices_)

        indices_2d = np.arange(n_samples, dtype=np.int64).reshape(-1, 1)
        ros = RandomOverSampler(
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state,
        )
        resampled_idx_2d, _ = ros.fit_resample(indices_2d, y_binary)
        selected_indices = np.asarray(resampled_idx_2d, dtype=np.int64).ravel()
        self.sample_indices_ = selected_indices
        return self._slice_pair(X, y, selected_indices)

    @staticmethod
    def _slice_pair(
        X: pd.DataFrame | np.ndarray[Any, Any],
        y: Any,
        indices: np.ndarray[Any, Any],
    ) -> tuple[pd.DataFrame | np.ndarray[Any, Any], Any]:
        if isinstance(X, pd.DataFrame):
            X_out: pd.DataFrame | np.ndarray[Any, Any] = X.iloc[indices].reset_index(drop=True)
        else:
            X_out = np.asarray(X)[indices].copy()

        if isinstance(y, pd.Series):
            y_out: Any = y.iloc[indices].reset_index(drop=True)
        else:
            y_out = np.asarray(y, dtype="float64")[indices].copy()
        return X_out, y_out
