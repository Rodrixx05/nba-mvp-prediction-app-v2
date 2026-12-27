"""Unit tests for deterministic MVP postprocessing rules (ADR-005)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_core.postprocessing import postprocess_mvp_predictions


def test_clipping_and_non_mutation() -> None:
    df = pd.DataFrame(
        {
            "player_id": ["p1", "p2", "p3", "p4"],
            "pred_share_raw": [1.084, -0.068, np.nan, np.inf],
            "games_pct": [0.95, 0.95, 0.95, 0.95],
        }
    )
    snapshot = df.copy(deep=True)
    out = postprocess_mvp_predictions(df)

    pd.testing.assert_frame_equal(df, snapshot)
    assert out.loc[0, "pred_share_raw"] == pytest.approx(1.0)
    assert out.loc[1, "pred_share_raw"] == pytest.approx(0.0)
    assert out.loc[2, "pred_share_raw"] == pytest.approx(0.0)
    assert out.loc[3, "pred_share_raw"] == pytest.approx(1.0)
    assert (
        not out[["pred_share_raw", "pred_share_adj", "pred_votes", "pred_rank"]].isna().any().any()
    )


def test_65_game_cba_rule_top_15_and_total_share_scaling() -> None:
    # 18 players: 1 ineligible superstar (0.792), 17 eligible descending
    rows = [
        {"player_id": "inelig_star", "pred_share_raw": 0.99, "games_pct": 0.792},
        {"player_id": "edge_elig", "pred_share_raw": 0.80, "games_pct": 0.793},
    ]
    for idx in range(1, 17):
        rows.append(
            {
                "player_id": f"elig_{idx:02d}",
                "pred_share_raw": round(0.75 - idx * 0.04, 4),
                "games_pct": 0.90,
            }
        )
    df = pd.DataFrame(rows)
    out = postprocess_mvp_predictions(df, num_contenders=15, total_share=2.6, max_votes=1000)

    inelig = out.loc[out["player_id"] == "inelig_star"].iloc[0]
    assert not inelig["is_eligible_65g"]
    assert inelig["pred_votes"] == 0
    assert inelig["pred_share_adj"] == 0.0

    edge = out.loc[out["player_id"] == "edge_elig"].iloc[0]
    assert edge["is_eligible_65g"]
    assert edge["pred_rank"] == 1

    # Exactly top 15 eligible contenders receive positive adjusted share / votes
    positive_adj = out.loc[out["pred_share_adj"] > 0.0]
    assert len(positive_adj) == 15
    assert out["pred_share_adj"].sum() == pytest.approx(2.6, abs=0.01)
    assert str(out["pred_votes"].dtype) == "int64"
    assert str(out["pred_rank"].dtype) == "int64"

    # #16 and #17 eligible players still preserve deterministic rank > 15
    elig_15 = out.loc[out["player_id"] == "elig_15"].iloc[0]
    elig_16 = out.loc[out["player_id"] == "elig_16"].iloc[0]
    assert elig_15["pred_share_adj"] == 0.0
    assert elig_15["pred_rank"] == 16
    assert elig_16["pred_rank"] == 17


def test_zero_sum_guard_and_custom_max_votes() -> None:
    df = pd.DataFrame(
        {
            "player_id": ["p1", "p2", "p3"],
            "pred_share_raw": [0.0, -0.2, 0.5],
            "games_pct": [0.90, 0.85, 0.10],  # only p3 has >0 but is ineligible
        }
    )
    out = postprocess_mvp_predictions(df)
    assert (out["pred_share_adj"] == 0.0).all()
    assert (out["pred_votes"] == 0).all()
    assert not out.isna().any().any()
    assert str(out["pred_votes"].dtype) == "int64"

    # Custom max_votes = 1010
    df2 = pd.DataFrame(
        {
            "player_id": ["a", "b"],
            "pred_share_raw": [0.8, 0.2],
            "games_pct": [0.9, 0.9],
        }
    )
    out2 = postprocess_mvp_predictions(df2, max_votes=1010)
    assert out2["pred_votes"].sum() == round(2.6 * 1010)


def test_empty_dataframe_returns_typed_columns() -> None:
    empty = pd.DataFrame({"player_id": [], "pred_share_raw": [], "games_pct": []})
    out = postprocess_mvp_predictions(empty)
    assert out.empty
    assert str(out["pred_votes"].dtype) == "int64"
    assert str(out["pred_rank"].dtype) == "int64"
    assert str(out["is_eligible_65g"].dtype) == "bool"
