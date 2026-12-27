"""Offline unit tests for leakage-free ML pipelines, metrics, gates, and safe serialization."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_core.contracts.constants import ACTIVE_MODEL_FAMILIES, FEATURE_COLUMNS
from nba_core.features import AdjustCols, build_preprocessing_pipeline
from nba_core.ml import (
    DEFAULT_HYPERPARAMS,
    MODEL_FAMILY_TO_FORMAT,
    ArtifactIntegrityError,
    ContenderRandomOverSampler,
    MvpEvaluationMetrics,
    build_training_pipeline,
    compute_mvp_metrics,
    cross_validate_by_season,
    evaluate_quality_gates,
    load_model_bundle,
    save_estimator,
    save_preprocessing,
    split_train_val_seasons,
)


def test_zero_forbidden_serialization_imports_in_nba_core() -> None:
    package_root = Path(__file__).resolve().parents[2] / "packages" / "nba_core"
    forbidden_patterns = (
        re.compile(r"\bpickle\.loads?\b"),
        re.compile(r"\bimport\s+pickle\b"),
        re.compile(r"\bfrom\s+pickle\s+import\b"),
        re.compile(r"\bdill\b"),
        re.compile(r"\bcloudpickle\b"),
    )
    violations: list[str] = []
    for py_file in package_root.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            if pattern.search(content):
                violations.append(f"{py_file.name}: matched {pattern.pattern}")
    assert violations == [], f"Forbidden unsafe serialization found: {violations}"


def test_contender_random_oversampler_preserves_continuous_target(
    synthetic_mvp_df: pd.DataFrame,
) -> None:
    X = synthetic_mvp_df.loc[:, list(FEATURE_COLUMNS)]
    y = synthetic_mvp_df["share"]

    sampler = ContenderRandomOverSampler(sampling_strategy=0.4, random_state=23)
    X_res, y_res = sampler.fit_resample(X, y)

    assert isinstance(X_res, pd.DataFrame)
    assert list(X_res.columns) == list(FEATURE_COLUMNS)
    assert len(X_res) > len(X)
    assert y_res.dtype == y.dtype
    n_pos = int((y_res > 0.0).sum())
    n_neg = int((y_res == 0.0).sum())
    assert pytest.approx(n_pos / n_neg, abs=0.05) == 0.4

    # Ratio already >= sampling_strategy -> skip gracefully
    X_balanced = X.iloc[:10].copy()
    y_balanced = pd.Series([0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    X_b_out, y_b_out = sampler.fit_resample(X_balanced, y_balanced)
    assert len(X_b_out) == len(X_balanced)
    pd.testing.assert_series_equal(y_b_out, y_balanced)


def test_split_train_val_seasons_and_xgb_typo_fix(synthetic_mvp_df: pd.DataFrame) -> None:
    assert DEFAULT_HYPERPARAMS["XGBV2"]["colsample_bytree"] == 0.7
    assert "colsamples_bytree" not in DEFAULT_HYPERPARAMS["XGBV2"]

    with_legacy = pd.concat(
        [synthetic_mvp_df, synthetic_mvp_df.iloc[[0]].assign(season=1980)],
        ignore_index=True,
    )
    train_df, val_df, val_seasons = split_train_val_seasons(with_legacy, val_seasons_count=6)
    assert val_seasons == [2020, 2021, 2022, 2023, 2024, 2025]
    assert int(train_df["season"].min()) >= 1982
    assert set(train_df["season"]).isdisjoint(set(val_df["season"]))


def test_group_kfold_cross_validation_no_leakage(synthetic_mvp_df: pd.DataFrame) -> None:
    pipeline = build_training_pipeline(
        "LGBMV2",
        hyperparams={"n_estimators": 10, "num_leaves": 7},
    )
    result = cross_validate_by_season(
        pipeline,
        synthetic_mvp_df,
        synthetic_mvp_df["share"],
        synthetic_mvp_df["season"],
        n_splits=5,
    )
    assert len(result.oof_predictions) == len(synthetic_mvp_df)
    assert not np.isnan(result.oof_predictions).any()
    assert (result.oof_predictions >= 0.0).all()
    assert (result.oof_predictions <= 1.0).all()

    seen_val_seasons: set[int] = set()
    for fold in result.fold_results:
        # Every season appears in exactly one validation fold (0 overlap across folds)
        assert seen_val_seasons.isdisjoint(fold.val_seasons)
        seen_val_seasons.update(fold.val_seasons)
    assert seen_val_seasons == set(synthetic_mvp_df["season"].unique())


def test_compute_mvp_metrics_true_mae_no_contenders() -> None:
    df_eval = pd.DataFrame(
        {
            "season": [2024, 2024, 2024, 2024, 2024, 2024],
            "share": [0.90, 0.60, 0.30, 0.0, 0.0, 0.0],
            "pred_share_raw": [0.85, 0.55, 0.25, 0.04, 0.04, 0.04],
            "games_pct": [0.95, 0.92, 0.90, 0.90, 0.90, 0.90],
        }
    )
    metrics = compute_mvp_metrics(df_eval)
    assert metrics.top1_hit_rate == pytest.approx(1.0)
    assert metrics.ndcg_at_5 == pytest.approx(1.0)
    assert metrics.spearman_contenders == pytest.approx(1.0)
    # True MAE on non-contenders must be 0.04 (NOT sqrt(0.04) = 0.20!)
    assert metrics.mae_no_contenders == pytest.approx(0.04)
    assert metrics.r2_share > 0.90


def test_quality_gates_pass_and_fail_conditions() -> None:
    good = MvpEvaluationMetrics(
        top1_hit_rate=0.67,
        ndcg_at_5=0.91,
        spearman_contenders=0.82,
        mae_share_adj=0.015,
        mae_no_contenders=0.005,
        rmse_share=0.05,
        r2_share=0.72,
    )
    assert evaluate_quality_gates(good, artifact_checks_ok=True).passed
    assert evaluate_quality_gates(good, artifact_checks_ok=True, previous_prod_metrics=good).passed

    # Artifact integrity failure
    bad_art = evaluate_quality_gates(good, artifact_checks_ok=False)
    assert not bad_art.passed
    assert not bad_art.checks["technical_sanity"]

    # Low R2 and low ranking metrics
    weak = MvpEvaluationMetrics(
        top1_hit_rate=0.33,
        ndcg_at_5=0.70,
        spearman_contenders=0.40,
        mae_share_adj=0.015,
        mae_no_contenders=0.01,
        rmse_share=0.12,
        r2_share=0.40,
    )
    weak_report = evaluate_quality_gates(weak, artifact_checks_ok=True)
    assert not weak_report.passed
    assert not weak_report.checks["technical_sanity"]
    assert not weak_report.checks["ranking_quality"]

    # Regression > +15% on mae_share_adj
    regressed = MvpEvaluationMetrics(
        top1_hit_rate=0.67,
        ndcg_at_5=0.91,
        spearman_contenders=0.82,
        mae_share_adj=0.018,  # +20% vs 0.015
        mae_no_contenders=0.005,
        rmse_share=0.05,
        r2_share=0.72,
    )
    reg_report = evaluate_quality_gates(
        regressed, artifact_checks_ok=True, previous_prod_metrics=good
    )
    assert not reg_report.passed
    assert not reg_report.checks["no_regression"]


@pytest.mark.parametrize("model_family", ACTIVE_MODEL_FAMILIES)
def test_safe_serialization_roundtrip_and_sha256_tamper_detection(
    tmp_path: Path,
    synthetic_mvp_df: pd.DataFrame,
    model_family: str,
) -> None:
    fast_params: dict[str, object] = {"n_estimators": 8}
    pipeline = build_training_pipeline(model_family, hyperparams=fast_params)
    pipeline.fit(synthetic_mvp_df, synthetic_mvp_df["share"])

    expected_preds = np.asarray(pipeline.predict(synthetic_mvp_df), dtype="float64")

    # Save preprocessing bundle (.skops) and estimator (.txt / .skops / .ubj)
    prep_pipe = build_preprocessing_pipeline()
    prep_pipe.fit(synthetic_mvp_df)
    assert isinstance(prep_pipe.named_steps["adjust"], AdjustCols)

    prep_path = tmp_path / "preprocessing.skops"
    prep_sha = save_preprocessing(prep_pipe, prep_path)

    ext = MODEL_FAMILY_TO_FORMAT[model_family]
    model_path = tmp_path / f"{model_family.lower()}.{ext}"
    model_sha = save_estimator(pipeline.named_steps["estimator"], model_family, model_path)

    bundle = load_model_bundle(
        model_path=model_path,
        model_format=ext,
        model_sha256=model_sha,
        preprocessing_path=prep_path,
        preprocessing_sha256=prep_sha,
    )
    loaded_preds = bundle.predict(synthetic_mvp_df)
    np.testing.assert_allclose(loaded_preds, expected_preds, rtol=1e-5, atol=1e-5)

    # Tampering with model SHA-256 must abort with ArtifactIntegrityError
    with pytest.raises(ArtifactIntegrityError):
        load_model_bundle(
            model_path=model_path,
            model_format=ext,
            model_sha256="0" * 64,
            preprocessing_path=prep_path,
            preprocessing_sha256=prep_sha,
        )

    # Tampering with preprocessing bytes must abort with ArtifactIntegrityError
    prep_path.write_bytes(prep_path.read_bytes() + b"tamper")
    with pytest.raises(ArtifactIntegrityError):
        load_model_bundle(
            model_path=model_path,
            model_format=ext,
            model_sha256=model_sha,
            preprocessing_path=prep_path,
            preprocessing_sha256=prep_sha,
        )
