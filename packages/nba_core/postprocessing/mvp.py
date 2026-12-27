"""Deterministic MVP prediction postprocessing (ADR-005).

Execution order (strictly preserved):
1. Clip raw predictions to ``[0.0, 1.0]`` (``float64``).
2. Apply 65-game CBA eligibility rule (``games_pct >= 0.793``); zero ineligible share.
3. Compute deterministic ``pred_rank`` (``method="min"``, descending) on post-clip,
   post-65g-filter ``pred_share_raw`` so ranks #1..#530 never suffer rounding ties.
4. Keep top ``num_contenders`` (15) eligible players for vote-share scaling.
5. Guard ``sum_share == 0.0`` -> ``pred_share_adj = 0.0``, ``pred_votes = 0`` (no NaN/errors).
6. Rescale top eligible contenders to ``total_share = 2.6``, round integer ``pred_votes``,
   and recompute ``pred_share_adj = round(pred_votes / max_votes, 3)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_core.contracts.constants import (
    CBA_ELIGIBILITY_GAMES_PCT,
    DEFAULT_MAX_VOTES,
    DEFAULT_NUM_CONTENDERS,
    TOTAL_MVP_SHARE,
)


def postprocess_mvp_predictions(
    df: pd.DataFrame,
    *,
    pred_col: str = "pred_share_raw",
    games_pct_col: str = "games_pct",
    num_contenders: int = DEFAULT_NUM_CONTENDERS,
    total_share: float = TOTAL_MVP_SHARE,
    max_votes: int = DEFAULT_MAX_VOTES,
    eligibility_threshold: float = CBA_ELIGIBILITY_GAMES_PCT,
) -> pd.DataFrame:
    """Apply deterministic clipping, 65-game eligibility, top-N scaling, and ranking."""
    if pred_col not in df.columns:
        raise ValueError(f"Missing prediction column {pred_col!r}")
    if games_pct_col not in df.columns:
        raise ValueError(f"Missing games_pct column {games_pct_col!r}")
    if num_contenders < 1:
        raise ValueError(f"num_contenders must be >= 1, got {num_contenders}")
    if max_votes < 1:
        raise ValueError(f"max_votes must be >= 1, got {max_votes}")
    if total_share < 0.0:
        raise ValueError(f"total_share must be >= 0.0, got {total_share}")

    result = df.copy()
    if result.empty:
        result["pred_share_raw"] = pd.Series(dtype="float64")
        result["is_eligible_65g"] = pd.Series(dtype="bool")
        result["pred_share_adj"] = pd.Series(dtype="float64")
        result["pred_votes"] = pd.Series(dtype="int64")
        result["pred_rank"] = pd.Series(dtype="int64")
        return result

    # 1. Strict clipping to [0.0, 1.0] (guards NaN/inf -> finite float64)
    raw_numeric = (
        pd.to_numeric(result[pred_col], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    )
    raw_clipped = np.clip(np.nan_to_num(raw_numeric, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    result["pred_share_raw"] = raw_clipped.astype("float64")

    # 2. 65-game CBA eligibility filter (65 / 82 ~= 0.7927 -> 0.793)
    games_pct = (
        pd.to_numeric(result[games_pct_col], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    )
    eligible_mask = games_pct >= eligibility_threshold
    result["is_eligible_65g"] = eligible_mask

    eligible_raw_share = np.where(eligible_mask, raw_clipped, 0.0)

    # 3. Deterministic rank on post-clip, post-65g-filter pred_share_raw
    rank_series = pd.Series(eligible_raw_share, index=result.index)
    result["pred_rank"] = rank_series.rank(method="min", ascending=False).astype("int64")

    # 4. Identify top `num_contenders` eligible players with positive share
    eligible_indices = np.flatnonzero(eligible_mask)
    if eligible_indices.size > 0:
        order = np.argsort(-eligible_raw_share[eligible_indices], kind="mergesort")
        top_positions = eligible_indices[order[:num_contenders]]
    else:
        top_positions = np.array([], dtype=np.int64)

    scaled_shares = np.zeros(len(result), dtype="float64")
    if top_positions.size > 0:
        top_raw = eligible_raw_share[top_positions]
        sum_share = float(top_raw.sum())
        # 5. Zero-sum guard (e.g., Day 1 of season or all-ineligible slate)
        if sum_share > 0.0:
            # 6. Rescale top contenders to total_share = 2.6
            scaled_shares[top_positions] = (top_raw / sum_share) * total_share

    pred_votes = np.rint(scaled_shares * max_votes).astype("int64")
    pred_share_adj = np.round(pred_votes.astype("float64") / float(max_votes), 3)

    result["pred_votes"] = pred_votes
    result["pred_share_adj"] = pred_share_adj.astype("float64")
    return result
