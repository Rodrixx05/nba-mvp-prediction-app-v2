"""Shared offline fixtures for `tests/nba_core`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_core.contracts.constants import FEATURE_COLUMNS

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "bref_html"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to offline Basketball Reference HTML fixtures."""
    return FIXTURES_DIR


def make_synthetic_mvp_dataset(
    *,
    seasons: range = range(2016, 2026),
    players_per_season: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic NBA MVP dataset for offline ML tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for season in seasons:
        raw_scores = np.zeros(players_per_season, dtype="float64")
        for idx in range(players_per_season):
            is_star = idx < 5
            pts_pg = float(rng.uniform(25.0, 34.0) if is_star else rng.uniform(6.0, 20.0))
            per = float(rng.uniform(25.0, 33.0) if is_star else rng.uniform(10.0, 19.0))
            ws = float(rng.uniform(11.0, 17.0) if is_star else rng.uniform(0.5, 6.5))
            bpm = float(rng.uniform(6.5, 13.0) if is_star else rng.uniform(-3.0, 2.5))
            vorp = float(rng.uniform(5.0, 10.0) if is_star else rng.uniform(-0.5, 2.5))
            win_pct = float(rng.uniform(0.58, 0.78) if is_star else rng.uniform(0.28, 0.62))
            games_pct = float(rng.uniform(0.80, 0.98) if is_star else rng.uniform(0.30, 0.95))
            raw_scores[idx] = max(0.0, 0.35 * ws + 0.4 * bpm + 5.0 * win_pct)

            rows.append(
                {
                    "season": int(season),
                    "player_id": f"player{season}_{idx:02d}",
                    "player_name": f"Player {idx}",
                    "team": "OKC" if is_star else "SAC",
                    "mp_pg": float(rng.uniform(32.0, 37.0) if is_star else rng.uniform(12.0, 30.0)),
                    "fg_pg": round(pts_pg * 0.36, 1),
                    "fg2_pg": round(pts_pg * 0.27, 1),
                    "ft_pg": round(pts_pg * 0.18, 1),
                    "fta_pg": round(pts_pg * 0.22, 1),
                    "trb_pg": float(rng.uniform(5.0, 13.0) if is_star else rng.uniform(2.0, 7.0)),
                    "ast_pg": float(rng.uniform(5.0, 10.5) if is_star else rng.uniform(1.0, 5.0)),
                    "stl_pg": float(rng.uniform(1.0, 2.0) if is_star else rng.uniform(0.3, 1.2)),
                    "blk_pg": float(rng.uniform(0.4, 2.0) if is_star else rng.uniform(0.1, 1.0)),
                    "tov_pg": float(rng.uniform(2.0, 3.8) if is_star else rng.uniform(0.8, 2.5)),
                    "pts_pg": pts_pg,
                    "gs_pct": float(rng.uniform(0.95, 1.0) if is_star else rng.uniform(0.0, 0.9)),
                    "per": per,
                    "usg_pct": float(
                        rng.uniform(0.28, 0.36) if is_star else rng.uniform(0.12, 0.24)
                    ),
                    "ows": round(ws * 0.65, 1),
                    "dws": round(ws * 0.35, 1),
                    "ws": ws,
                    "ws_per_48": float(
                        rng.uniform(0.22, 0.32) if is_star else rng.uniform(0.03, 0.14)
                    ),
                    "bpm": bpm,
                    "obpm": bpm * 0.75,
                    "vorp": vorp,
                    "win_pct": win_pct,
                    "games_pct": games_pct,
                }
            )

        # Assign realistic MVP shares to top 5 stars
        start = len(rows) - players_per_season
        order = np.argsort(-raw_scores[:5])
        target_shares = [0.92, 0.70, 0.45, 0.20, 0.08]
        for rank_idx, star_pos in enumerate(order):
            rows[start + int(star_pos)]["share"] = target_shares[rank_idx]
        for idx in range(5, players_per_season):
            rows[start + idx]["share"] = 0.0

    df = pd.DataFrame(rows)
    assert all(col in df.columns for col in FEATURE_COLUMNS)
    return df


@pytest.fixture
def synthetic_mvp_df() -> pd.DataFrame:
    """Return a deterministic 10-season synthetic dataset (2016-2025)."""
    return make_synthetic_mvp_dataset()
