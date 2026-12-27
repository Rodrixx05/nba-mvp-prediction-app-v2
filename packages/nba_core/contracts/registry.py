"""Pydantic v2 contract for atomic `models/registry.json` manifest (ADR-006)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nba_core.contracts.constants import FEATURE_CONTRACT_VERSION

ModelFormat = Literal["ubj", "txt", "skops"]

_SHA256_HEX_RE = re.compile(r"^[a-f0-9]{64}$")


class ModelRegistryEntry(BaseModel):
    """Single signed model entry in `models/registry.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    version: str = Field(min_length=1)
    format: ModelFormat
    gcs_uri: str = Field(min_length=1)
    sha256: str
    preprocessing_uri: str = Field(min_length=1)
    preprocessing_sha256: str
    run_id: str = Field(min_length=1)
    active: bool

    @field_validator("sha256", "preprocessing_sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_HEX_RE.match(value):
            raise ValueError("SHA-256 digest must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("preprocessing_uri")
    @classmethod
    def _validate_preprocessing_uri(cls, value: str) -> str:
        if not value.startswith("gs://") or not value.endswith(".skops"):
            raise ValueError("preprocessing_uri must be a gs:// URI ending in '.skops'")
        return value

    @model_validator(mode="after")
    def _validate_uri_matches_format(self) -> ModelRegistryEntry:
        expected_suffix = f".{self.format}"
        if not self.gcs_uri.startswith("gs://") or not self.gcs_uri.endswith(expected_suffix):
            raise ValueError(
                f"gcs_uri must be a gs:// URI ending in '{expected_suffix}' (got {self.gcs_uri!r})"
            )
        return self


class ModelRegistry(BaseModel):
    """Atomic model registry manifest stored at `gs://nba-mvp-prediction-v2-bucket/models/registry.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default="1.0", min_length=1)
    updated_at: datetime
    feature_contract_version: str = Field(default=FEATURE_CONTRACT_VERSION, min_length=1)
    models: list[ModelRegistryEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_model_ids(self) -> ModelRegistry:
        ids = [entry.model_id for entry in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate model_id entries in models/registry.json")
        return self

    def active_models(self) -> list[ModelRegistryEntry]:
        """Return only entries marked active=True."""
        return [entry for entry in self.models if entry.active]
