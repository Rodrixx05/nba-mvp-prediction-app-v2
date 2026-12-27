"""Immutable domain, lakehouse, read-model, and ML contract constants."""

from __future__ import annotations

from typing import Final

# Platform & Lakehouse constants (ADR-002, ADR-003, ADR-008)
GCP_PROJECT_ID: Final[str] = "nba-mvp-prediction-app-v2"
GCP_REGION: Final[str] = "us-east1"
BIGQUERY_DATASET: Final[str] = "nba_mvp"
GCS_BUCKET: Final[str] = "nba-mvp-prediction-v2-bucket"
NBA_TIMEZONE: Final[str] = "America/New_York"

# Canonical BigQuery table names (5 stable tables, 0 ALTER TABLE)
BQ_TABLE_DIM_PLAYERS: Final[str] = "dim_players"
BQ_TABLE_FACT_DAILY_PLAYER_STATS: Final[str] = "fact_daily_player_stats"
BQ_TABLE_FACT_DAILY_PREDICTIONS: Final[str] = "fact_daily_predictions"
BQ_TABLE_FACT_HISTORICAL_MVP_AWARDS: Final[str] = "fact_historical_mvp_awards"
BQ_TABLE_ML_EXPERIMENT_RUNS: Final[str] = "ml_experiment_runs"

BQ_TABLES: Final[tuple[str, ...]] = (
    BQ_TABLE_DIM_PLAYERS,
    BQ_TABLE_FACT_DAILY_PLAYER_STATS,
    BQ_TABLE_FACT_DAILY_PREDICTIONS,
    BQ_TABLE_FACT_HISTORICAL_MVP_AWARDS,
    BQ_TABLE_ML_EXPERIMENT_RUNS,
)

# Public read-model & CDN contracts (ADR-003, ADR-004)
PUBLIC_VIEWS_PREFIX: Final[str] = "public_views"
SEASONS_INDEX_PATH: Final[str] = "public_views/seasons_index.json"
MODELS_REGISTRY_PATH: Final[str] = "models/registry.json"
BRONZE_HTML_PREFIX: Final[str] = "bronze_html"

SEASON_VIEW_MAX_GZIP_BYTES: Final[int] = 1_572_864  # 1.5 MiB hard ceiling (Option A1)
PUBLIC_VIEW_CONTENT_TYPE: Final[str] = "application/json; charset=utf-8"
PUBLIC_VIEW_CACHE_CONTROL: Final[str] = (
    "public, max-age=3600, s-maxage=14400, stale-while-revalidate=86400"
)
HISTORICAL_STATS_CACHE_CONTROL: Final[str] = "public, max-age=86400, immutable"

# MVP domain & ML constants (ADR-005, ADR-006)
FEATURE_CONTRACT_VERSION: Final[str] = "2.0.0"
HISTORICAL_MIN_SEASON: Final[int] = 1982
CBA_ELIGIBILITY_GAMES_PCT: Final[float] = 0.793
DEFAULT_NUM_CONTENDERS: Final[int] = 15
TOTAL_MVP_SHARE: Final[float] = 2.6
DEFAULT_MAX_VOTES: Final[int] = 1000
VAL_WINDOW_SEASONS: Final[int] = 6
MODEL_COMPARISON_EPSILON: Final[float] = 1e-4

ACTIVE_MODEL_FAMILIES: Final[tuple[str, ...]] = ("LGBMV2", "RFV2", "XGBV2")
ALLOWED_MODEL_FORMATS: Final[tuple[str, ...]] = ("ubj", "txt", "skops")

# Quality gate thresholds for annual_retrain promotion
QUALITY_GATE_MIN_R2_SHARE: Final[float] = 0.50
QUALITY_GATE_MIN_TOP1_HIT_RATE: Final[float] = 0.50
QUALITY_GATE_MIN_NDCG_AT_5: Final[float] = 0.80
QUALITY_GATE_MAX_MAE_REGRESSION_RATIO: Final[float] = 0.15

# Canonical column sets in fact_daily_player_stats
CONTEXT_COLUMNS: Final[tuple[str, ...]] = (
    "team",
    "pos",
    "age",
    "g",
    "gs",
    "gt",
)

# Exact 22 ML features in canonical order (ADR-001, ADR-005)
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "mp_pg",
    "fg_pg",
    "fg2_pg",
    "ft_pg",
    "fta_pg",
    "trb_pg",
    "ast_pg",
    "stl_pg",
    "blk_pg",
    "tov_pg",
    "pts_pg",
    "gs_pct",
    "per",
    "usg_pct",
    "ows",
    "dws",
    "ws",
    "ws_per_48",
    "bpm",
    "vorp",
    "win_pct",
    "games_pct",
)

# 24 extra per-game/advanced statistics stored in extra_stats JSON
EXTRA_STAT_COLUMNS: Final[tuple[str, ...]] = (
    "fga_pg",
    "fg_pct",
    "fg3_pg",
    "fg3a_pg",
    "fg3_pct",
    "fg2a_pg",
    "fg2_pct",
    "efg_pct",
    "ft_pct",
    "orb_pg",
    "drb_pg",
    "pf_pg",
    "ts_pct",
    "fg3a_rate",
    "fta_rate",
    "orb_pct",
    "drb_pct",
    "trb_pct",
    "ast_pct",
    "stl_pct",
    "blk_pct",
    "tov_pct",
    "obpm",
    "dbpm",
)
