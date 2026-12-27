"""Unit tests locking down Paso 0 frozen contracts."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pandera.errors
import pytest
from pydantic import ValidationError

from nba_core.contracts import (
    ACTIVE_MODEL_FAMILIES,
    BIGQUERY_DATASET,
    BQ_TABLES,
    CONTEXT_COLUMNS,
    DEFAULT_METRIC_CATALOG,
    DEFAULT_METRIC_CATALOG_MAP,
    DIM_PLAYERS_SCHEMA,
    EXTRA_STAT_COLUMNS,
    FACT_DAILY_PLAYER_STATS_SCHEMA,
    FACT_DAILY_PREDICTIONS_SCHEMA,
    FACT_HISTORICAL_MVP_AWARDS_SCHEMA,
    FEATURE_COLUMNS,
    GCP_PROJECT_ID,
    GCP_REGION,
    GCS_BUCKET,
    ML_EXPERIMENT_RUNS_SCHEMA,
    SEASON_VIEW_MAX_GZIP_BYTES,
    DimPlayerRecord,
    FactDailyPlayerStatsRecord,
    FactDailyPredictionRecord,
    FactHistoricalMvpAwardRecord,
    MlExperimentRunRecord,
    ModelDescriptor,
    ModelPredictionEntry,
    ModelRegistry,
    ModelRegistryEntry,
    PayloadBudgetExceededError,
    PlayerLatestSnapshot,
    PlayerModelTimeseries,
    SeasonIndexEntry,
    SeasonsIndex,
    SeasonTimeseries,
    SeasonView,
    nba_today,
    normalize_extra_column_name,
    resolve_metric_entry,
    serialize_season_view_gzip,
    validate_dataframe,
)

VALID_SHA256 = "a" * 64
VALID_PREPROC_SHA256 = "b" * 64


def test_platform_and_feature_constants() -> None:
    assert GCP_PROJECT_ID == "nba-mvp-prediction-app-v2"
    assert GCP_REGION == "us-east1"
    assert BIGQUERY_DATASET == "nba_mvp"
    assert GCS_BUCKET == "nba-mvp-prediction-v2-bucket"
    assert len(BQ_TABLES) == 5
    assert len(CONTEXT_COLUMNS) == 6
    assert len(FEATURE_COLUMNS) == 22
    assert len(EXTRA_STAT_COLUMNS) == 24
    assert ACTIVE_MODEL_FAMILIES == ("LGBMV2", "RFV2", "XGBV2")


def test_column_normalization_handles_legacy_derived_and_future_columns() -> None:
    assert normalize_extra_column_name("PTS_PG") == "pts_pg"
    assert normalize_extra_column_name("2P_PG") == "fg2_pg"
    assert normalize_extra_column_name("WS/48") == "ws_per_48"
    assert normalize_extra_column_name("#GS") == "gs_pct"
    assert normalize_extra_column_name("#W_RANK") == "win_pct_rank"
    assert normalize_extra_column_name("FG#_RANK") == "fg_pct_rank"
    assert normalize_extra_column_name("WS/48_RANK") == "ws_per_48_rank"
    assert normalize_extra_column_name("PTS_TOT") == "pts_tot"
    assert normalize_extra_column_name("3P_TOT") == "fg3_tot"
    assert normalize_extra_column_name("TRP-DBL") == "trp_dbl"
    assert normalize_extra_column_name("TRP-DBL_RANK") == "trp_dbl_rank"
    assert normalize_extra_column_name("New-BR-Metric%") == "new_br_metric_pct"


def test_nba_today_uses_america_new_york() -> None:
    # 2026-01-15 02:30 UTC is still 2026-01-14 21:30 EST in America/New_York
    late_night_utc = datetime(2026, 1, 15, 2, 30, tzinfo=UTC)
    assert nba_today(late_night_utc) == date(2026, 1, 14)


def test_five_bigquery_pydantic_and_pandera_contracts() -> None:
    now = datetime(2026, 4, 12, 14, 0, tzinfo=UTC)
    snap = date(2026, 4, 12)
    features = {col: 0.5 for col in FEATURE_COLUMNS}

    dim_rec = DimPlayerRecord(
        player_id="jokicni01",
        player_name="Nikola Jokic",
        first_seen_season=2016,
        last_seen_season=2026,
        updated_at=now,
    )
    validate_dataframe(pd.DataFrame([dim_rec.model_dump()]), DIM_PLAYERS_SCHEMA)

    stats_rec = FactDailyPlayerStatsRecord(
        snapshot_date=snap,
        season=2026,
        player_id="jokicni01",
        team="DEN",
        pos="C",
        age=31,
        g=72,
        gs=72,
        gt=82,
        extra_stats={"trp_dbl": 34},
        ingested_at=now,
        **features,
    )
    validate_dataframe(pd.DataFrame([stats_rec.model_dump()]), FACT_DAILY_PLAYER_STATS_SCHEMA)

    pred_rec = FactDailyPredictionRecord(
        snapshot_date=snap,
        season=2026,
        player_id="jokicni01",
        model_id="LGBMV2",
        model_version="2.0.0",
        pred_share_raw=0.84,
        pred_share_adj=0.861,
        pred_votes=861,
        pred_rank=1,
        is_eligible_65g=True,
        ingested_at=now,
    )
    validate_dataframe(pd.DataFrame([pred_rec.model_dump()]), FACT_DAILY_PREDICTIONS_SCHEMA)

    hist_rec = FactHistoricalMvpAwardRecord(
        season=2025,
        player_id="gilgesh01",
        player_name="Shai Gilgeous-Alexander",
        team="OKC",
        votes_won=913.0,
        max_votes=1000,
        share=0.913,
        is_mvp_winner=True,
        extra_stats={"obpm": 8.9},
        ingested_at=now,
        **features,
    )
    validate_dataframe(pd.DataFrame([hist_rec.model_dump()]), FACT_HISTORICAL_MVP_AWARDS_SCHEMA)

    run_rec = MlExperimentRunRecord(
        run_id="run-2026-lgbmv2",
        created_at=now,
        season_cutoff=2026,
        model_family="LGBMV2",
        model_version="2.0.0",
        val_seasons=[2021, 2022, 2023, 2024, 2025, 2026],
        hyperparams={"learning_rate": 0.05},
        top1_hit_rate=0.833,
        ndcg_at_5=0.94,
        spearman_contenders=0.88,
        mae_share_adj=0.045,
        rmse_share=0.052,
        r2_share=0.79,
        artifact_gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/lgbmv2/2.0.0/model.txt",
        artifact_sha256=VALID_SHA256,
        is_promoted=True,
    )
    validate_dataframe(pd.DataFrame([run_rec.model_dump()]), ML_EXPERIMENT_RUNS_SCHEMA)


def test_bigquery_contracts_reject_invalid_values() -> None:
    now = datetime(2026, 4, 12, 14, 0, tzinfo=UTC)

    with pytest.raises(ValidationError):
        DimPlayerRecord(
            player_id="jordami01",
            player_name="Michael Jordan*",
            first_seen_season=1985,
            last_seen_season=2003,
            updated_at=now,
        )

    with pytest.raises(ValidationError):
        MlExperimentRunRecord(
            run_id="bad-pickle",
            created_at=now,
            season_cutoff=2026,
            model_family="RFV2",
            model_version="2.0.0",
            val_seasons=[2021, 2022, 2023, 2024, 2025, 2026],
            hyperparams={},
            top1_hit_rate=0.5,
            ndcg_at_5=0.85,
            spearman_contenders=0.8,
            mae_share_adj=0.05,
            rmse_share=0.06,
            r2_share=0.75,
            artifact_gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/rf.pkl",
            artifact_sha256=VALID_SHA256,
            is_promoted=False,
        )

    dup_preds = pd.DataFrame(
        [
            {
                "snapshot_date": date(2026, 4, 12),
                "season": 2026,
                "player_id": "jokicni01",
                "model_id": "RFV2",
                "model_version": "2.0.0",
                "pred_share_raw": 0.8,
                "pred_share_adj": 0.82,
                "pred_votes": 820,
                "pred_rank": 1,
                "is_eligible_65g": True,
                "ingested_at": now,
            }
        ]
        * 2
    )
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_dataframe(dup_preds, FACT_DAILY_PREDICTIONS_SCHEMA)


def test_metric_catalog_coverage_and_safe_fallback() -> None:
    for col in FEATURE_COLUMNS:
        assert col in DEFAULT_METRIC_CATALOG_MAP
    for col in EXTRA_STAT_COLUMNS:
        assert col in DEFAULT_METRIC_CATALOG_MAP

    fallback = resolve_metric_entry("trp_dbl")
    assert fallback.key == "trp_dbl"
    assert fallback.label == "Trp Dbl"
    assert fallback.group == "extra"
    assert fallback.format == "decimal"
    assert fallback.decimals == 2


def test_seasons_index_and_season_view_option_a1_budget() -> None:
    now = datetime(2026, 6, 27, 13, 30, tzinfo=UTC)
    models = [
        ModelDescriptor(id="LGBMV2", label="LightGBM v2 (LGBMV2)", version="2.0.0"),
        ModelDescriptor(id="RFV2", label="Random Forest v2 (RFV2)", version="2.0.0"),
        ModelDescriptor(id="XGBV2", label="XGBoost v2 (XGBV2)", version="2.0.0"),
    ]
    index = SeasonsIndex(
        generated_at=now,
        default_season=2026,
        seasons=[
            SeasonIndexEntry(
                season=2026,
                label="Season 2025/26",
                min_snapshot_date=date(2025, 10, 22),
                latest_snapshot_date=date(2026, 4, 12),
                view_path="public_views/season_2026.json",
                models=models,
            ),
            SeasonIndexEntry(
                season=2025,
                label="Season 2024/25",
                min_snapshot_date=date(2024, 10, 22),
                latest_snapshot_date=date(2025, 4, 13),
                view_path="public_views/season_2025.json",
                models=models,
            ),
        ],
    )
    assert index.seasons[0].season == 2026

    # Simulate Option A1 full season (175 days x 530 players x 3 models)
    start_date = date(2025, 10, 22)
    dates = [start_date + timedelta(days=i) for i in range(175)]
    by_model: dict[str, dict[str, PlayerModelTimeseries]] = {}
    for model in models:
        player_map: dict[str, PlayerModelTimeseries] = {}
        for idx in range(530):
            is_contender = idx < 15
            player_map[f"playe{idx:04d}"] = PlayerModelTimeseries(
                pred_share_raw=[round(0.9 - idx * 0.04, 3) if is_contender else 0.0] * 175,
                pred_share_adj=[round(0.9 - idx * 0.04, 3) if is_contender else 0.0] * 175,
                pred_votes=[int((0.9 - idx * 0.04) * 1000) if is_contender else 0] * 175,
                pred_rank=[idx + 1] * 175,
            )
        by_model[model.id] = player_map

    view = SeasonView(
        season=2026,
        generated_at=now,
        min_snapshot_date=dates[0],
        latest_snapshot_date=dates[-1],
        models=models,
        metric_catalog=list(DEFAULT_METRIC_CATALOG),
        latest_snapshot=[
            PlayerLatestSnapshot(
                player_id="playe0000",
                player_name="Sample MVP",
                team="OKC",
                pos="PG",
                age=27,
                g=76,
                gs=76,
                gt=82,
                is_eligible_65g=True,
                predictions={
                    "RFV2": ModelPredictionEntry(
                        pred_share_raw=0.9,
                        pred_share_adj=0.9,
                        pred_votes=900,
                        pred_rank=1,
                    )
                },
                stats={"pts_pg": 32.1, "win_pct": 0.78, "games_pct": 0.927},
            )
        ],
        timeseries=SeasonTimeseries(dates=dates, by_model=by_model),
    )

    gz_bytes, raw_len, gz_len = serialize_season_view_gzip(view)
    assert len(gz_bytes) == gz_len
    assert raw_len > gz_len > 0
    assert gz_len < SEASON_VIEW_MAX_GZIP_BYTES

    with pytest.raises(PayloadBudgetExceededError):
        serialize_season_view_gzip(view, max_bytes=1024)


def test_model_registry_contract() -> None:
    now = datetime(2026, 6, 27, 13, 30, tzinfo=UTC)
    registry = ModelRegistry(
        updated_at=now,
        models=[
            ModelRegistryEntry(
                model_id="LGBMV2",
                model_family="LGBMV2",
                version="2.0.0",
                format="txt",
                gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/lgbmv2/2.0.0/model.txt",
                sha256=VALID_SHA256,
                preprocessing_uri="gs://nba-mvp-prediction-v2-bucket/models/lgbmv2/2.0.0/adjust_cols.skops",
                preprocessing_sha256=VALID_PREPROC_SHA256,
                run_id="run-1",
                active=True,
            ),
            ModelRegistryEntry(
                model_id="RFV2",
                model_family="RFV2",
                version="2.0.0",
                format="skops",
                gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/rfv2/2.0.0/model.skops",
                sha256=VALID_SHA256,
                preprocessing_uri="gs://nba-mvp-prediction-v2-bucket/models/rfv2/2.0.0/adjust_cols.skops",
                preprocessing_sha256=VALID_PREPROC_SHA256,
                run_id="run-2",
                active=True,
            ),
            ModelRegistryEntry(
                model_id="XGBV2",
                model_family="XGBV2",
                version="2.0.0",
                format="ubj",
                gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/xgbv2/2.0.0/model.ubj",
                sha256=VALID_SHA256,
                preprocessing_uri="gs://nba-mvp-prediction-v2-bucket/models/xgbv2/2.0.0/adjust_cols.skops",
                preprocessing_sha256=VALID_PREPROC_SHA256,
                run_id="run-3",
                active=True,
            ),
        ],
    )
    assert len(registry.active_models()) == 3

    # Rejects pickle format or mismatched extension
    with pytest.raises(ValidationError):
        ModelRegistryEntry(
            model_id="BAD",
            model_family="XGBV2",
            version="2.0.0",
            format="ubj",
            gcs_uri="gs://nba-mvp-prediction-v2-bucket/models/bad.pkl",
            sha256=VALID_SHA256,
            preprocessing_uri="gs://nba-mvp-prediction-v2-bucket/models/pre.skops",
            preprocessing_sha256=VALID_PREPROC_SHA256,
            run_id="run-bad",
            active=True,
        )
