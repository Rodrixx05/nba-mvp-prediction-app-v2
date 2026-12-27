"""Mandatory promotion quality gates for annual MVP model retraining (ADR-005)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from nba_core.contracts.constants import (
    QUALITY_GATE_MAX_MAE_REGRESSION_RATIO,
    QUALITY_GATE_MIN_NDCG_AT_5,
    QUALITY_GATE_MIN_R2_SHARE,
    QUALITY_GATE_MIN_TOP1_HIT_RATE,
)
from nba_core.ml.metrics import MvpEvaluationMetrics


@dataclass(frozen=True)
class QualityGateReport:
    """Result of evaluating all 3 mandatory promotion quality gates."""

    passed: bool
    checks: dict[str, bool]
    reasons: tuple[str, ...]


def evaluate_quality_gates(
    metrics: MvpEvaluationMetrics,
    *,
    artifact_checks_ok: bool,
    previous_prod_metrics: MvpEvaluationMetrics | None = None,
    min_r2_share: float = QUALITY_GATE_MIN_R2_SHARE,
    min_top1_hit_rate: float = QUALITY_GATE_MIN_TOP1_HIT_RATE,
    min_ndcg_at_5: float = QUALITY_GATE_MIN_NDCG_AT_5,
    max_mae_regression_ratio: float = QUALITY_GATE_MAX_MAE_REGRESSION_RATIO,
) -> QualityGateReport:
    """Enforce the 3 mandatory quality gates before updating ``models/registry.json``."""
    reasons: list[str] = []

    metric_values = metrics.to_dict()
    all_finite = all(math.isfinite(val) for val in metric_values.values())
    if not all_finite:
        non_finite = [name for name, val in metric_values.items() if not math.isfinite(val)]
        reasons.append(f"Non-finite metric values detected: {non_finite}")

    if not artifact_checks_ok:
        reasons.append("Artifact integrity/SHA-256 verification failed")

    r2_ok = all_finite and metrics.r2_share >= min_r2_share
    if not r2_ok:
        reasons.append(f"r2_share ({metrics.r2_share:.4f}) < minimum ({min_r2_share:.4f})")

    technical_sanity_ok = artifact_checks_ok and all_finite and r2_ok

    top1_ok = all_finite and metrics.top1_hit_rate >= min_top1_hit_rate
    if not top1_ok:
        reasons.append(
            f"top1_hit_rate ({metrics.top1_hit_rate:.4f}) < minimum ({min_top1_hit_rate:.4f})"
        )

    ndcg_ok = all_finite and metrics.ndcg_at_5 >= min_ndcg_at_5
    if not ndcg_ok:
        reasons.append(f"ndcg_at_5 ({metrics.ndcg_at_5:.4f}) < minimum ({min_ndcg_at_5:.4f})")

    ranking_quality_ok = top1_ok and ndcg_ok

    if previous_prod_metrics is None:
        no_regression_ok = True
    else:
        max_allowed_mae = previous_prod_metrics.mae_share_adj * (1.0 + max_mae_regression_ratio)
        no_regression_ok = all_finite and metrics.mae_share_adj <= max_allowed_mae
        if not no_regression_ok:
            reasons.append(
                f"mae_share_adj ({metrics.mae_share_adj:.4f}) exceeds "
                f"+{max_mae_regression_ratio * 100:.0f}% ceiling ({max_allowed_mae:.4f}) "
                f"vs prod ({previous_prod_metrics.mae_share_adj:.4f})"
            )

    checks = {
        "technical_sanity": technical_sanity_ok,
        "ranking_quality": ranking_quality_ok,
        "no_regression": no_regression_ok,
    }
    return QualityGateReport(
        passed=all(checks.values()),
        checks=checks,
        reasons=tuple(reasons),
    )
