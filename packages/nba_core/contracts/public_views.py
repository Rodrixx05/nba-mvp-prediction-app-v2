"""Pydantic v2 contracts for GCS public read-models (Option A1 < 1.5 MB gzip)."""

from __future__ import annotations

import gzip
import json
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nba_core.contracts.constants import (
    HISTORICAL_MIN_SEASON,
    SEASON_VIEW_MAX_GZIP_BYTES,
)
from nba_core.contracts.metric_catalog import MetricCatalogEntry


class PayloadBudgetExceededError(ValueError):
    """Raised when a serialized season read-model exceeds the gzip size budget."""

    def __init__(self, season: int, gzip_bytes: int, max_bytes: int) -> None:
        self.season = season
        self.gzip_bytes = gzip_bytes
        self.max_bytes = max_bytes
        super().__init__(
            f"season_{season}.json gzip payload ({gzip_bytes:,} bytes) exceeds "
            f"Option A1 budget ({max_bytes:,} bytes)"
        )


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelDescriptor(_StrictFrozenModel):
    """UI-facing descriptor for an active or historical model."""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    version: str = Field(min_length=1)


class SeasonIndexEntry(_StrictFrozenModel):
    """Single season metadata entry inside `public_views/seasons_index.json`."""

    season: int = Field(ge=HISTORICAL_MIN_SEASON)
    label: str = Field(min_length=1)
    min_snapshot_date: date
    latest_snapshot_date: date
    view_path: str = Field(min_length=1)
    models: list[ModelDescriptor] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_dates(self) -> SeasonIndexEntry:
        if self.latest_snapshot_date < self.min_snapshot_date:
            raise ValueError("latest_snapshot_date must be >= min_snapshot_date")
        return self


class SeasonsIndex(_StrictFrozenModel):
    """Contract for `public_views/seasons_index.json`."""

    schema_version: str = Field(default="1.0", min_length=1)
    generated_at: datetime
    default_season: int = Field(ge=HISTORICAL_MIN_SEASON)
    seasons: list[SeasonIndexEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_seasons_order_and_default(self) -> SeasonsIndex:
        season_numbers = [entry.season for entry in self.seasons]
        if len(season_numbers) != len(set(season_numbers)):
            raise ValueError("Duplicate season entries in seasons_index.json")
        if season_numbers != sorted(season_numbers, reverse=True):
            raise ValueError("seasons[] must be sorted in descending order by season")
        if self.default_season not in season_numbers:
            raise ValueError("default_season must exist in seasons[]")
        return self


class ModelPredictionEntry(_StrictFrozenModel):
    """Prediction payload for a single (player, model) on the latest snapshot date."""

    pred_share_raw: float = Field(ge=0.0, le=1.0)
    pred_share_adj: float = Field(ge=0.0, le=2.6)
    pred_votes: int = Field(ge=0)
    pred_rank: int = Field(ge=1)


class PlayerLatestSnapshot(_StrictFrozenModel):
    """Latest-date player snapshot with flattened stats (22 ML + extra_stats)."""

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team: str = Field(min_length=2, max_length=5)
    pos: str | None = None
    age: int | None = Field(default=None, ge=18, le=60)
    g: int | None = Field(default=None, ge=0)
    gs: int | None = Field(default=None, ge=0)
    gt: int | None = Field(default=None, ge=0)
    is_eligible_65g: bool
    predictions: dict[str, ModelPredictionEntry]
    stats: dict[str, float | int | str | None] = Field(default_factory=dict)


class PlayerModelTimeseries(_StrictFrozenModel):
    """Columnar daily prediction series for one (model_id, player_id)."""

    pred_share_raw: list[float | None]
    pred_share_adj: list[float | None]
    pred_votes: list[int | None]
    pred_rank: list[int | None]


class SeasonTimeseries(_StrictFrozenModel):
    """Columnar timeseries for all daily players (Option A1)."""

    dates: list[date]
    by_model: dict[str, dict[str, PlayerModelTimeseries]]

    @model_validator(mode="after")
    def _validate_alignment(self) -> SeasonTimeseries:
        expected_len = len(self.dates)
        if self.dates != sorted(self.dates) or len(self.dates) != len(set(self.dates)):
            raise ValueError("timeseries.dates must be strictly ascending and unique")
        for model_id, players in self.by_model.items():
            for player_id, series in players.items():
                for field_name in ("pred_share_raw", "pred_share_adj", "pred_votes", "pred_rank"):
                    values: list[Any] = getattr(series, field_name)
                    if len(values) != expected_len:
                        raise ValueError(
                            f"Length mismatch for timeseries.by_model[{model_id!r}]"
                            f"[{player_id!r}].{field_name}: "
                            f"expected {expected_len}, got {len(values)}"
                        )
        return self


class SeasonView(_StrictFrozenModel):
    """Contract for `public_views/season_{YYYY}.json` (Option A1, < 1.5 MB gzip)."""

    schema_version: str = Field(default="1.0", min_length=1)
    season: int = Field(ge=HISTORICAL_MIN_SEASON)
    generated_at: datetime
    min_snapshot_date: date
    latest_snapshot_date: date
    models: list[ModelDescriptor] = Field(min_length=1)
    metric_catalog: list[MetricCatalogEntry] = Field(min_length=1)
    latest_snapshot: list[PlayerLatestSnapshot]
    timeseries: SeasonTimeseries

    @model_validator(mode="after")
    def _validate_season_consistency(self) -> SeasonView:
        if self.latest_snapshot_date < self.min_snapshot_date:
            raise ValueError("latest_snapshot_date must be >= min_snapshot_date")
        declared_model_ids = {m.id for m in self.models}
        for model_id in self.timeseries.by_model:
            if model_id not in declared_model_ids:
                raise ValueError(f"timeseries model_id {model_id!r} not declared in models[]")
        return self


def serialize_season_view_gzip(
    view: SeasonView,
    max_bytes: int = SEASON_VIEW_MAX_GZIP_BYTES,
    compresslevel: int = 9,
) -> tuple[bytes, int, int]:
    """Serialize `SeasonView` to compact gzipped JSON and enforce the < 1.5 MB budget.

    Returns `(gzipped_bytes, raw_byte_size, gzip_byte_size)`.
    """
    raw_dict = view.model_dump(mode="json")
    raw_bytes = json.dumps(raw_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    gzipped_bytes = gzip.compress(raw_bytes, compresslevel=compresslevel)
    if len(gzipped_bytes) >= max_bytes:
        raise PayloadBudgetExceededError(
            season=view.season,
            gzip_bytes=len(gzipped_bytes),
            max_bytes=max_bytes,
        )
    return gzipped_bytes, len(raw_bytes), len(gzipped_bytes)
