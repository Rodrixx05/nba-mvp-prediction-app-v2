"""Safe model & preprocessing serialization with SHA-256 verification (ADR-006).

Unsafe binary deserializers are strictly forbidden anywhere in this module.
Allowed formats only:
- ``.txt`` for LightGBM
- ``.ubj`` for XGBoost
- ``.skops`` for scikit-learn estimators and ``AdjustCols`` / preprocessing pipelines
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import skops.io as sio
import xgboost as xgb

from nba_core.contracts.constants import ALLOWED_MODEL_FORMATS
from nba_core.ml.pipelines import MODEL_FAMILY_TO_FORMAT

# Explicit allowlist prefixes for skops.io.load (never blind trusted=True)
_ALLOWED_SKOPS_MODULE_PREFIXES: tuple[str, ...] = (
    "sklearn.",
    "numpy.",
    "builtins.",
    "nba_core.features.transformers.",
)
_ALLOWED_SKOPS_EXACT_TYPES: frozenset[str] = frozenset(
    {
        "builtins.dict",
        "builtins.float",
        "builtins.int",
        "builtins.list",
        "builtins.slice",
        "builtins.str",
        "builtins.tuple",
        "nba_core.features.transformers.AdjustCols",
        "nba_core.features.transformers.DropPlayersMultiTeams",
        "nba_core.features.transformers.FeatureSelector",
        "numpy.dtype",
        "numpy.ndarray",
        "numpy.random.mtrand.RandomState",
        "numpy.random._mt19937.MT19937",
        "scipy.sparse._csr.csr_matrix",
        "sklearn.ensemble._forest.RandomForestRegressor",
        "sklearn.pipeline.Pipeline",
        "sklearn.tree._classes.DecisionTreeRegressor",
        "sklearn.tree._tree.Tree",
    }
)


class ArtifactIntegrityError(ValueError):
    """Raised when a model or preprocessing artifact fails SHA-256 or safety checks."""


def compute_sha256(target: Path | bytes) -> str:
    """Compute lowercase 64-char SHA-256 hex digest for a file path or raw bytes."""
    hasher = hashlib.sha256()
    if isinstance(target, bytes):
        hasher.update(target)
        return hasher.hexdigest()

    if not target.is_file():
        raise ArtifactIntegrityError(f"Artifact file not found: {target}")
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifact_sha256(file_path: Path, expected_sha256: str) -> str:
    """Verify ``file_path`` matches ``expected_sha256`` or raise ``ArtifactIntegrityError``."""
    actual = compute_sha256(file_path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected}, got {actual}"
        )
    return actual


def _resolve_trusted_skops_types(file_path: Path) -> list[str]:
    """Validate every untrusted type reported by ``skops`` against the explicit allowlist."""
    untrusted = sio.get_untrusted_types(file=file_path)
    rejected: list[str] = []
    trusted: list[str] = []
    for type_name in untrusted:
        if type_name in _ALLOWED_SKOPS_EXACT_TYPES or type_name.startswith(
            _ALLOWED_SKOPS_MODULE_PREFIXES
        ):
            # Still reject known dangerous callables even if under builtins/numpy
            if type_name.startswith(("builtins.eval", "builtins.exec", "builtins.open")):
                rejected.append(type_name)
                continue
            trusted.append(type_name)
        else:
            rejected.append(type_name)
    if rejected:
        raise ArtifactIntegrityError(
            f"Disallowed types in skops artifact {file_path.name}: {sorted(rejected)}"
        )
    return trusted


def save_estimator(estimator: Any, model_family: str, output_path: Path) -> str:
    """Save a trained estimator in its canonical safe format and return its SHA-256 hex."""
    expected_format = MODEL_FAMILY_TO_FORMAT.get(model_family)
    if expected_format is None:
        raise ValueError(f"Unsupported model_family for serialization: {model_family!r}")
    if output_path.suffix != f".{expected_format}":
        raise ValueError(
            f"Expected suffix '.{expected_format}' for {model_family}, got {output_path.suffix!r}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if expected_format == "txt":
        booster = estimator.booster_ if hasattr(estimator, "booster_") else estimator
        booster.save_model(str(output_path))
    elif expected_format == "ubj":
        # Save native UBJSON booster directly to stay compatible with sklearn 1.10+
        # (xgboost 2.1.x sklearn wrapper's save_model looks up removed `_estimator_type`).
        booster = estimator.get_booster() if hasattr(estimator, "get_booster") else estimator
        booster.save_model(str(output_path))
    else:
        sio.dump(estimator, output_path)
    return compute_sha256(output_path)


def load_estimator(
    file_path: Path,
    model_format: str,
    *,
    expected_sha256: str | None = None,
) -> Any:
    """Load an estimator safely (``.txt``, ``.ubj``, or allowlisted ``.skops``)."""
    if model_format not in ALLOWED_MODEL_FORMATS:
        raise ValueError(
            f"Unsupported model_format {model_format!r}; allowed: {ALLOWED_MODEL_FORMATS}"
        )
    if expected_sha256 is not None:
        verify_artifact_sha256(file_path, expected_sha256)
    elif not file_path.is_file():
        raise ArtifactIntegrityError(f"Model artifact not found: {file_path}")

    if model_format == "txt":
        return lgb.Booster(model_file=str(file_path))
    if model_format == "ubj":
        model = xgb.XGBRegressor()
        model.load_model(str(file_path))
        return model

    trusted_types = _resolve_trusted_skops_types(file_path)
    return sio.load(file_path, trusted=trusted_types)


def save_preprocessing(transformer: Any, output_path: Path) -> str:
    """Serialize a fitted preprocessing transformer/pipeline as ``.skops`` and return SHA-256."""
    if output_path.suffix != ".skops":
        raise ValueError(f"Preprocessing artifact must end in '.skops', got {output_path.suffix!r}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(transformer, output_path)
    return compute_sha256(output_path)


def load_preprocessing(
    file_path: Path,
    *,
    expected_sha256: str | None = None,
) -> Any:
    """Load a fitted preprocessing ``.skops`` artifact after SHA-256 & type allowlist checks."""
    if expected_sha256 is not None:
        verify_artifact_sha256(file_path, expected_sha256)
    elif not file_path.is_file():
        raise ArtifactIntegrityError(f"Preprocessing artifact not found: {file_path}")

    trusted_types = _resolve_trusted_skops_types(file_path)
    return sio.load(file_path, trusted=trusted_types)


@dataclass(frozen=True)
class ModelBundle:
    """Verified estimator + fitted preprocessing pipeline guaranteeing zero train/serving skew."""

    model_format: str
    estimator: Any
    preprocessing: Any
    model_sha256: str
    preprocessing_sha256: str

    def predict(self, X: pd.DataFrame) -> np.ndarray[Any, Any]:
        """Transform ``X`` using the fitted ``preprocessing`` bundle and return raw predictions."""
        X_prepared = self.preprocessing.transform(X)
        preds = self.estimator.predict(X_prepared)
        return np.asarray(preds, dtype="float64")


def load_model_bundle(
    *,
    model_path: Path,
    model_format: str,
    model_sha256: str,
    preprocessing_path: Path,
    preprocessing_sha256: str,
) -> ModelBundle:
    """Verify BOTH model and preprocessing SHA-256 digests and return a ready ``ModelBundle``."""
    verified_model_sha = verify_artifact_sha256(model_path, model_sha256)
    verified_prep_sha = verify_artifact_sha256(preprocessing_path, preprocessing_sha256)

    estimator = load_estimator(model_path, model_format)
    preprocessing = load_preprocessing(preprocessing_path)
    return ModelBundle(
        model_format=model_format,
        estimator=estimator,
        preprocessing=preprocessing,
        model_sha256=verified_model_sha,
        preprocessing_sha256=verified_prep_sha,
    )
