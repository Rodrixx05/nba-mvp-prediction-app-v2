"""Unit tests for `packages/nba_core/features` transformers and pipeline."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError  # type: ignore[import-untyped]

from nba_core.contracts.constants import FEATURE_COLUMNS
from nba_core.features import (
    AdjustCols,
    DropPlayersMultiTeams,
    FeatureSelector,
    build_preprocessing_pipeline,
    filter_historical_cutoff,
)
from nba_core.scraping.exceptions import MissingRequiredFeaturesError


def test_drop_players_multi_teams_vectorized_and_homonym_safe() -> None:
    raw = pd.DataFrame(
        [
            {
                "player_id": "jonesch01",
                "player_name": "Charles Jones",
                "season": 1985,
                "team": "TOT",
            },
            {
                "player_id": "jonesch01",
                "player_name": "Charles Jones",
                "season": 1985,
                "team": "WSB",
            },
            {
                "player_id": "jonesch01",
                "player_name": "Charles Jones",
                "season": 1985,
                "team": "CHI",
            },
            {
                "player_id": "jonesch02",
                "player_name": "Charles Jones",
                "season": 1985,
                "team": "PHO",
            },
        ]
    )
    snapshot = raw.copy(deep=True)
    out = DropPlayersMultiTeams().fit_transform(raw)

    pd.testing.assert_frame_equal(raw, snapshot)  # no in-place mutation
    assert len(out) == 2
    assert set(zip(out["player_id"], out["team"], strict=True)) == {
        ("jonesch01", "TOT"),
        ("jonesch02", "PHO"),
    }


def test_adjust_cols_learns_q25_in_fit_and_fixes_obpm_bpm_bug() -> None:
    train = pd.DataFrame(
        {
            "games_pct": [0.10, 0.20, 0.40, 0.60, 0.80, 1.00],
            "per": [22.0, 20.0, 18.0, 17.0, 16.0, 15.0],
            "usg_pct": [0.30, 0.28, 0.25, 0.22, 0.20, 0.18],
            "ws_per_48": [0.20, 0.18, 0.15, 0.12, 0.10, 0.08],
            "bpm": [8.0, 6.0, 4.0, 2.0, 1.0, 0.5],
            "obpm": [6.0, 5.0, 3.0, 1.5, 0.8, 0.2],
        }
    )
    train_copy = train.copy(deep=True)

    transformer = AdjustCols()
    with pytest.raises(NotFittedError):
        transformer.transform(train)

    transformer.fit(train)
    assert transformer.games_pct_q25_ == pytest.approx(float(train["games_pct"].quantile(0.25)))

    # Serving DataFrame has completely different distribution; MUST reuse frozen train q25_
    serving = pd.DataFrame(
        {
            "games_pct": [0.15, 0.50, 0.90],
            "per": [30.0, 25.0, 20.0],
            "usg_pct": [0.35, 0.30, 0.25],
            "ws_per_48": [0.30, 0.20, 0.15],
            "bpm": [12.0, 8.0, 5.0],
            "obpm": [10.0, 6.0, 4.0],
        }
    )
    serving_copy = serving.copy(deep=True)
    out = transformer.transform(serving)

    # Zero mutation of inputs
    pd.testing.assert_frame_equal(train, train_copy)
    pd.testing.assert_frame_equal(serving, serving_copy)

    # Only row 0 (0.15 < 0.25) is adjusted; BOTH bpm and obpm set to -5.0
    assert out.loc[0, "per"] == pytest.approx(5.0)
    assert out.loc[0, "usg_pct"] == pytest.approx(0.05)
    assert out.loc[0, "ws_per_48"] == pytest.approx(0.0)
    assert out.loc[0, "bpm"] == pytest.approx(-5.0)
    assert out.loc[0, "obpm"] == pytest.approx(-5.0)

    # Rows 1 & 2 untouched
    assert out.loc[1, "bpm"] == pytest.approx(8.0)
    assert out.loc[1, "obpm"] == pytest.approx(6.0)
    assert out.loc[2, "per"] == pytest.approx(20.0)


def test_feature_selector_enforces_exact_22_order(synthetic_mvp_df: pd.DataFrame) -> None:
    shuffled = synthetic_mvp_df.loc[:, list(reversed(synthetic_mvp_df.columns))]
    selected = FeatureSelector().fit_transform(shuffled)
    assert tuple(selected.columns) == FEATURE_COLUMNS
    assert len(selected.columns) == 22

    with pytest.raises(MissingRequiredFeaturesError) as exc_info:
        FeatureSelector().fit(synthetic_mvp_df.drop(columns=["vorp", "win_pct"]))
    assert set(exc_info.value.missing_columns) == {"vorp", "win_pct"}


def test_filter_historical_cutoff_excludes_pre_1982() -> None:
    df = pd.DataFrame(
        {
            "season": [1980, 1981, 1982, 2025],
            "gs": [-10, -10, 50, 70],
            "gs_pct": [-1.0, -1.0, 0.7, 1.0],
        }
    )
    filtered = filter_historical_cutoff(df)
    assert list(filtered["season"]) == [1982, 2025]
    assert (filtered["gs"] >= 0).all()


def test_preprocessing_pipeline_roundtrip(synthetic_mvp_df: pd.DataFrame) -> None:
    pipe = build_preprocessing_pipeline()
    transformed = pipe.fit_transform(synthetic_mvp_df)
    assert tuple(transformed.columns) == FEATURE_COLUMNS
    assert all(str(dtype) == "float64" for dtype in transformed.dtypes)
