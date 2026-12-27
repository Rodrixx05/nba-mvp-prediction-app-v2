"""Pydantic v2 and Pandera schemas for the 5 canonical BigQuery tables (dataset: nba_mvp)."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nba_core.contracts.constants import (
    FEATURE_COLUMNS,
    HISTORICAL_MIN_SEASON,
    NBA_TIMEZONE,
    VAL_WINDOW_SEASONS,
)

SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")
ALLOWED_ARTIFACT_SUFFIXES = (".ubj", ".txt", ".skops")
UTC_TIMESTAMP_DTYPE = pd.DatetimeTZDtype(tz="UTC")


def nba_today(now: datetime | None = None) -> date:
    """Return the current NBA calendar date in America/New_York (ADR-008)."""
    tz = ZoneInfo(NBA_TIMEZONE)
    current = datetime.now(tz=tz) if now is None else now.astimezone(tz)
    return current.date()


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DimPlayerRecord(_StrictFrozenModel):
    """Canonical player dimension (`nba_mvp.dim_players`)."""

    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    first_seen_season: int = Field(ge=HISTORICAL_MIN_SEASON)
    last_seen_season: int = Field(ge=HISTORICAL_MIN_SEASON)
    updated_at: datetime

    @field_validator("player_name")
    @classmethod
    def _no_hof_asterisk(cls, value: str) -> str:
        if value.endswith("*"):
            raise ValueError("player_name must not contain Hall of Fame '*' suffix")
        return value

    @model_validator(mode="after")
    def _check_season_range(self) -> DimPlayerRecord:
        if self.last_seen_season < self.first_seen_season:
            raise ValueError("last_seen_season must be >= first_seen_season")
        return self


class FactDailyPlayerStatsRecord(_StrictFrozenModel):
    """Daily player snapshot (`nba_mvp.fact_daily_player_stats`)."""

    snapshot_date: date
    season: int = Field(ge=HISTORICAL_MIN_SEASON)
    player_id: str = Field(min_length=1)
    # 6 context columns
    team: str = Field(min_length=2, max_length=5)
    pos: str | None = None
    age: int | None = Field(default=None, ge=18, le=60)
    g: int | None = Field(default=None, ge=0)
    gs: int | None = Field(default=None, ge=0)
    gt: int | None = Field(default=None, ge=0)
    # 22 typed ML features
    mp_pg: float | None = None
    fg_pg: float | None = None
    fg2_pg: float | None = None
    ft_pg: float | None = None
    fta_pg: float | None = None
    trb_pg: float | None = None
    ast_pg: float | None = None
    stl_pg: float | None = None
    blk_pg: float | None = None
    tov_pg: float | None = None
    pts_pg: float | None = None
    gs_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    per: float | None = None
    usg_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    ows: float | None = None
    dws: float | None = None
    ws: float | None = None
    ws_per_48: float | None = None
    bpm: float | None = None
    vorp: float | None = None
    win_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    games_pct: float | None = Field(default=None, ge=0.0, le=1.5)
    # Extra statistics and future BR columns without ALTER TABLE
    extra_stats: dict[str, Any] = Field(default_factory=dict)
    ingested_at: datetime


class FactDailyPredictionRecord(_StrictFrozenModel):
    """LONG-format daily model prediction (`nba_mvp.fact_daily_predictions`)."""

    snapshot_date: date
    season: int = Field(ge=HISTORICAL_MIN_SEASON)
    player_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    pred_share_raw: float = Field(ge=0.0, le=1.0)
    pred_share_adj: float = Field(ge=0.0, le=2.6)
    pred_votes: int = Field(ge=0)
    pred_rank: int = Field(ge=1)
    is_eligible_65g: bool
    ingested_at: datetime


class FactHistoricalMvpAwardRecord(_StrictFrozenModel):
    """Master historical training record (`nba_mvp.fact_historical_mvp_awards`)."""

    season: int = Field(ge=HISTORICAL_MIN_SEASON)
    player_id: str = Field(min_length=1)
    player_name: str = Field(min_length=1)
    team: str = Field(min_length=2, max_length=5)
    votes_won: float = Field(ge=0.0)
    max_votes: int = Field(ge=1)
    share: float = Field(ge=0.0, le=1.0)
    is_mvp_winner: bool
    # 22 typed ML features
    mp_pg: float | None = None
    fg_pg: float | None = None
    fg2_pg: float | None = None
    ft_pg: float | None = None
    fta_pg: float | None = None
    trb_pg: float | None = None
    ast_pg: float | None = None
    stl_pg: float | None = None
    blk_pg: float | None = None
    tov_pg: float | None = None
    pts_pg: float | None = None
    gs_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    per: float | None = None
    usg_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    ows: float | None = None
    dws: float | None = None
    ws: float | None = None
    ws_per_48: float | None = None
    bpm: float | None = None
    vorp: float | None = None
    win_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    games_pct: float | None = Field(default=None, ge=0.0, le=1.5)
    extra_stats: dict[str, Any] = Field(default_factory=dict)
    ingested_at: datetime


class MlExperimentRunRecord(_StrictFrozenModel):
    """Experiment tracking record (`nba_mvp.ml_experiment_runs`)."""

    run_id: str = Field(min_length=1)
    created_at: datetime
    season_cutoff: int = Field(ge=HISTORICAL_MIN_SEASON)
    model_family: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    val_seasons: list[int] = Field(
        min_length=VAL_WINDOW_SEASONS,
        max_length=VAL_WINDOW_SEASONS,
    )
    hyperparams: dict[str, Any]
    top1_hit_rate: float = Field(ge=0.0, le=1.0)
    ndcg_at_5: float = Field(ge=0.0, le=1.0)
    spearman_contenders: float = Field(ge=-1.0, le=1.0)
    mae_share_adj: float = Field(ge=0.0)
    rmse_share: float = Field(ge=0.0)
    r2_share: float
    artifact_gcs_uri: str = Field(min_length=1)
    artifact_sha256: str
    is_promoted: bool

    @field_validator("artifact_gcs_uri")
    @classmethod
    def _validate_safe_artifact_uri(cls, value: str) -> str:
        if not value.startswith("gs://"):
            raise ValueError("artifact_gcs_uri must start with 'gs://'")
        if not value.endswith(ALLOWED_ARTIFACT_SUFFIXES):
            raise ValueError(
                f"artifact_gcs_uri must end with one of {ALLOWED_ARTIFACT_SUFFIXES}; "
                "pickle artifacts are forbidden"
            )
        return value

    @field_validator("artifact_sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not SHA256_HEX_RE.match(value):
            raise ValueError("artifact_sha256 must be a 64-character lowercase hex digest")
        return value


def _feature_pandera_columns() -> dict[str, pa.Column]:
    bounded_unit = {"gs_pct", "usg_pct", "win_pct"}
    columns: dict[str, pa.Column] = {}
    for col in FEATURE_COLUMNS:
        checks = []
        if col in bounded_unit:
            checks.append(pa.Check.in_range(0.0, 1.0))
        elif col == "games_pct":
            checks.append(pa.Check.in_range(0.0, 1.5))
        columns[col] = pa.Column(float, nullable=True, checks=checks, coerce=True)
    return columns


DIM_PLAYERS_SCHEMA = pa.DataFrameSchema(
    {
        "player_id": pa.Column(str, nullable=False, unique=True),
        "player_name": pa.Column(str, nullable=False),
        "first_seen_season": pa.Column(
            int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)
        ),
        "last_seen_season": pa.Column(
            int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)
        ),
        "updated_at": pa.Column(UTC_TIMESTAMP_DTYPE, nullable=False, coerce=True),
    },
    strict=True,
    coerce=True,
)

FACT_DAILY_PLAYER_STATS_SCHEMA = pa.DataFrameSchema(
    {
        "snapshot_date": pa.Column(object, nullable=False),
        "season": pa.Column(int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)),
        "player_id": pa.Column(str, nullable=False),
        "team": pa.Column(str, nullable=False),
        "pos": pa.Column(str, nullable=True),
        "age": pa.Column(float, nullable=True, coerce=True),
        "g": pa.Column(float, nullable=True, checks=pa.Check.ge(0), coerce=True),
        "gs": pa.Column(float, nullable=True, checks=pa.Check.ge(0), coerce=True),
        "gt": pa.Column(float, nullable=True, checks=pa.Check.ge(0), coerce=True),
        **_feature_pandera_columns(),
        "extra_stats": pa.Column(object, nullable=True),
        "ingested_at": pa.Column(UTC_TIMESTAMP_DTYPE, nullable=False, coerce=True),
    },
    unique=["snapshot_date", "player_id"],
    strict=True,
    coerce=False,
)

FACT_DAILY_PREDICTIONS_SCHEMA = pa.DataFrameSchema(
    {
        "snapshot_date": pa.Column(object, nullable=False),
        "season": pa.Column(int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)),
        "player_id": pa.Column(str, nullable=False),
        "model_id": pa.Column(str, nullable=False),
        "model_version": pa.Column(str, nullable=False),
        "pred_share_raw": pa.Column("float64", nullable=False, checks=pa.Check.in_range(0.0, 1.0)),
        "pred_share_adj": pa.Column("float64", nullable=False, checks=pa.Check.in_range(0.0, 2.6)),
        "pred_votes": pa.Column("int64", nullable=False, checks=pa.Check.ge(0)),
        "pred_rank": pa.Column("int64", nullable=False, checks=pa.Check.ge(1)),
        "is_eligible_65g": pa.Column(bool, nullable=False),
        "ingested_at": pa.Column(UTC_TIMESTAMP_DTYPE, nullable=False, coerce=True),
    },
    unique=["snapshot_date", "player_id", "model_id"],
    strict=True,
    coerce=False,
)

FACT_HISTORICAL_MVP_AWARDS_SCHEMA = pa.DataFrameSchema(
    {
        "season": pa.Column(int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)),
        "player_id": pa.Column(str, nullable=False),
        "player_name": pa.Column(str, nullable=False),
        "team": pa.Column(str, nullable=False),
        "votes_won": pa.Column("float64", nullable=False, checks=pa.Check.ge(0.0)),
        "max_votes": pa.Column("int64", nullable=False, checks=pa.Check.ge(1)),
        "share": pa.Column("float64", nullable=False, checks=pa.Check.in_range(0.0, 1.0)),
        "is_mvp_winner": pa.Column(bool, nullable=False),
        **_feature_pandera_columns(),
        "extra_stats": pa.Column(object, nullable=True),
        "ingested_at": pa.Column(UTC_TIMESTAMP_DTYPE, nullable=False, coerce=True),
    },
    unique=["season", "player_id"],
    strict=True,
    coerce=False,
)

ML_EXPERIMENT_RUNS_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": pa.Column(str, nullable=False, unique=True),
        "created_at": pa.Column(UTC_TIMESTAMP_DTYPE, nullable=False, coerce=True),
        "season_cutoff": pa.Column(int, nullable=False, checks=pa.Check.ge(HISTORICAL_MIN_SEASON)),
        "model_family": pa.Column(str, nullable=False),
        "model_version": pa.Column(str, nullable=False),
        "val_seasons": pa.Column(object, nullable=False),
        "hyperparams": pa.Column(object, nullable=False),
        "top1_hit_rate": pa.Column("float64", nullable=False, checks=pa.Check.in_range(0.0, 1.0)),
        "ndcg_at_5": pa.Column("float64", nullable=False, checks=pa.Check.in_range(0.0, 1.0)),
        "spearman_contenders": pa.Column(
            "float64", nullable=False, checks=pa.Check.in_range(-1.0, 1.0)
        ),
        "mae_share_adj": pa.Column("float64", nullable=False, checks=pa.Check.ge(0.0)),
        "rmse_share": pa.Column("float64", nullable=False, checks=pa.Check.ge(0.0)),
        "r2_share": pa.Column("float64", nullable=False),
        "artifact_gcs_uri": pa.Column(str, nullable=False),
        "artifact_sha256": pa.Column(str, nullable=False),
        "is_promoted": pa.Column(bool, nullable=False),
    },
    strict=True,
    coerce=False,
)


def validate_dataframe(df: pd.DataFrame, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """Validate a pandas DataFrame against a canonical Pandera schema."""
    validated: pd.DataFrame = schema.validate(df, lazy=True)
    return validated
