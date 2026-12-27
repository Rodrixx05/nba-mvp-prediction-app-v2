"""Leakage-free MLOps pipelines, ranking metrics, quality gates, and safe serialization."""

from nba_core.ml.gates import QualityGateReport, evaluate_quality_gates
from nba_core.ml.metrics import MvpEvaluationMetrics, compute_mvp_metrics
from nba_core.ml.pipelines import (
    DEFAULT_HYPERPARAMS,
    MODEL_FAMILY_TO_FORMAT,
    build_estimator,
    build_training_pipeline,
)
from nba_core.ml.resampling import ContenderRandomOverSampler
from nba_core.ml.serialization import (
    ArtifactIntegrityError,
    ModelBundle,
    compute_sha256,
    load_estimator,
    load_model_bundle,
    load_preprocessing,
    save_estimator,
    save_preprocessing,
    verify_artifact_sha256,
)
from nba_core.ml.validation import (
    CrossValidationResult,
    FoldResult,
    cross_validate_by_season,
    split_train_val_seasons,
)

__all__ = [
    "DEFAULT_HYPERPARAMS",
    "MODEL_FAMILY_TO_FORMAT",
    "ArtifactIntegrityError",
    "ContenderRandomOverSampler",
    "CrossValidationResult",
    "FoldResult",
    "ModelBundle",
    "MvpEvaluationMetrics",
    "QualityGateReport",
    "build_estimator",
    "build_training_pipeline",
    "compute_mvp_metrics",
    "compute_sha256",
    "cross_validate_by_season",
    "evaluate_quality_gates",
    "load_estimator",
    "load_model_bundle",
    "load_preprocessing",
    "save_estimator",
    "save_preprocessing",
    "split_train_val_seasons",
    "verify_artifact_sha256",
]
