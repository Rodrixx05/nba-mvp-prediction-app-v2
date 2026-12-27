"""Offline tests for `packages/nba_core/scraping` using realistic HTML fixtures."""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nba_core.contracts.constants import FEATURE_COLUMNS
from nba_core.scraping import (
    BasketballReferenceClient,
    BrefFetchError,
    BrefParseError,
    BrefRateLimitError,
    HttpResponse,
    MissingRequiredFeaturesError,
    ResilientBrefHttpClient,
    build_bronze_html_path,
    consolidate_multi_team_rows,
    merge_season_tables,
    normalize_team_code,
    parse_advanced_table,
    parse_mvp_awards_table,
    parse_per_game_table,
    parse_standings_table,
    parse_totals_table,
    strip_hof_asterisk,
)


class _FakeTransport:
    def __init__(self, responses: list[HttpResponse] | dict[str, HttpResponse]) -> None:
        self._responses = responses
        self.calls: list[str] = []
        self._index = 0

    def get(self, url: str, *, timeout: float, headers: Mapping[str, str]) -> HttpResponse:
        assert timeout > 0
        assert "User-Agent" in headers
        self.calls.append(url)
        if isinstance(self._responses, dict):
            return self._responses[url]
        resp = self._responses[self._index]
        self._index += 1
        return resp


class _RecordingBronzeWriter:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def write(self, path: str, payload: bytes, content_type: str = "application/gzip") -> None:
        self.objects[path] = (payload, content_type)


def test_player_id_and_hof_asterisk_extraction(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "per_game_2025.html").read_text(encoding="utf-8")
    df = parse_per_game_table(html, season=2025)

    # data-append-csv extraction
    sga = df.loc[df["player_id"] == "gilgesh01"].iloc[0]
    assert sga["player_name"] == "Shai Gilgeous-Alexander"
    assert sga["team"] == "OKC"

    # href fallback + HoF '*' stripping strictly from player_name
    jokic = df.loc[df["player_id"] == "jokicni01"].iloc[0]
    assert jokic["player_name"] == "Nikola Jokic"
    assert "*" not in jokic["player_name"]

    # Zero-games guard on gs_pct
    zero_g = df.loc[df["player_id"] == "zerog01"].iloc[0]
    assert zero_g["gs_pct"] == 0.0

    # 2TM normalized to TOT; repeating thead and League Average skipped
    assert "TOT" in set(df["team"])
    assert "2TM" not in set(df["team"])
    assert "League Average" not in set(df["player_name"])


def test_normalize_team_and_strip_hof() -> None:
    assert normalize_team_code("2TM") == "TOT"
    assert normalize_team_code("3tm") == "TOT"
    assert normalize_team_code("OKC") == "OKC"
    assert strip_hof_asterisk("Michael Jordan*") == "Michael Jordan"


def test_advanced_parser_scales_rates_and_preserves_ts_pct(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "advanced_2025.html").read_text(encoding="utf-8")
    df = parse_advanced_table(html, season=2025)

    # Autonomous MP* drop (does not touch totals DataFrame)
    assert not any(col == "mp" or col.startswith("mp_") for col in df.columns)

    sga = df.loc[df["player_id"] == "gilgesh01"].iloc[0]
    assert sga["ts_pct"] == pytest.approx(0.637)  # untouched [0, 1]
    assert sga["usg_pct"] == pytest.approx(0.348)  # 34.8 / 100
    assert sga["orb_pct"] == pytest.approx(0.028)  # 2.8 / 100
    assert sga["ast_pct"] == pytest.approx(0.313)  # 31.3 / 100


def test_standings_comment_at_index_zero_and_missing_error(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "standings_2025.html").read_text(encoding="utf-8")
    assert html.startswith("<!--expanded_standings")

    df = parse_standings_table(html, season=2025)
    okc = df.loc[df["team"] == "OKC"].iloc[0]
    assert okc["gt"] == 82
    assert okc["win_pct"] == pytest.approx(round(68 / 82, 3))

    with pytest.raises(BrefParseError) as exc_info:
        parse_standings_table("<html><body>no standings</body></html>", season=2025, url="test://s")
    assert exc_info.value.table_id == "expanded_standings"


def test_totals_ephemeral_trpdbl_schema_drift(fixtures_dir: Path) -> None:
    pg = parse_per_game_table(
        (fixtures_dir / "per_game_2025.html").read_text(encoding="utf-8"), 2025
    )
    tot_2025 = parse_totals_table(
        (fixtures_dir / "totals_2025_with_trpdbl.html").read_text(encoding="utf-8"), 2025
    )
    adv = parse_advanced_table(
        (fixtures_dir / "advanced_2025.html").read_text(encoding="utf-8"), 2025
    )
    st = parse_standings_table(
        (fixtures_dir / "standings_2025.html").read_text(encoding="utf-8"), 2025
    )

    merged_2025 = merge_season_tables(pg, tot_2025, adv, st)
    jokic = merged_2025.loc[merged_2025["player_id"] == "jokicni01"].iloc[0]
    assert jokic["extra_stats"]["trp_dbl"] == 34

    # 2026 totals without Trp-Dbl parses cleanly with zero error
    tot_2026 = parse_totals_table(
        (fixtures_dir / "totals_2026_no_trpdbl.html").read_text(encoding="utf-8"), 2026
    )
    assert "trp_dbl" not in tot_2026.columns
    assert "pts_tot" in tot_2026.columns


def test_mvp_awards_published_and_empty_unpublished(fixtures_dir: Path) -> None:
    awards_2025 = parse_mvp_awards_table(
        (fixtures_dir / "awards_2025.html").read_text(encoding="utf-8"), season=2025
    )
    assert len(awards_2025) == 3
    winner = awards_2025.loc[awards_2025["is_mvp_winner"]].iloc[0]
    assert winner["player_id"] == "gilgesh01"
    assert winner["votes_won"] == pytest.approx(913.0)
    assert winner["max_votes"] == 1000
    assert winner["share"] == pytest.approx(0.913)
    giannis = awards_2025.loc[awards_2025["player_id"] == "antetgi01"].iloc[0]
    assert "*" not in giannis["player_name"]

    empty_2026 = parse_mvp_awards_table(
        (fixtures_dir / "awards_2026_empty.html").read_text(encoding="utf-8"), season=2026
    )
    assert empty_2026.empty
    assert list(empty_2026.columns) == [
        "season",
        "player_id",
        "player_name",
        "team",
        "votes_won",
        "max_votes",
        "share",
        "is_mvp_winner",
    ]
    assert str(empty_2026["max_votes"].dtype) == "int64"
    assert str(empty_2026["is_mvp_winner"].dtype) == "bool"


def test_homonyms_and_vectorized_tot_consolidation(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "homonyms_tot_1985.html").read_text(encoding="utf-8")
    pg = parse_per_game_table(html, season=1985)
    adv = parse_advanced_table(html, season=1985)
    st = parse_standings_table(html, season=1985)

    merged = merge_season_tables(pg, None, adv, st)
    assert len(merged) == 2
    assert set(merged["player_id"]) == {"jonesch01", "jonesch02"}

    # jonesch01: WSB (31 G, 40/82) + CHI (3 G, 38/82) -> TOT (34 G)
    j1 = merged.loc[merged["player_id"] == "jonesch01"].iloc[0]
    assert j1["team"] == "TOT"
    assert j1["gt"] == 82
    expected_wp = round((31 * round(40 / 82, 3) + 3 * round(38 / 82, 3)) / 34, 3)
    assert j1["win_pct"] == pytest.approx(expected_wp)

    # jonesch02 kept intact as separate Phoenix player
    j2 = merged.loc[merged["player_id"] == "jonesch02"].iloc[0]
    assert j2["team"] == "PHO"
    assert j2["win_pct"] == pytest.approx(round(36 / 82, 3))


def test_consolidate_zero_games_and_zero_gt_guards() -> None:
    df = pd.DataFrame(
        [
            {
                "player_id": "p1",
                "season": 2025,
                "team": "TOT",
                "g": 0,
                "gs": 0,
                "gt": 0,
                "win_pct": 0.0,
            },
            {
                "player_id": "p1",
                "season": 2025,
                "team": "AAA",
                "g": 0,
                "gs": 0,
                "gt": 0,
                "win_pct": 0.5,
            },
            {
                "player_id": "p1",
                "season": 2025,
                "team": "BBB",
                "g": 0,
                "gs": 0,
                "gt": 0,
                "win_pct": 0.2,
            },
        ]
    )
    out = consolidate_multi_team_rows(df)
    assert len(out) == 1
    assert out.iloc[0]["win_pct"] == 0.0
    assert out.iloc[0]["gs_pct"] == 0.0
    assert out.iloc[0]["games_pct"] == 0.0


def test_missing_required_features_aborts_explicitly(fixtures_dir: Path) -> None:
    html = (fixtures_dir / "homonyms_tot_1985.html").read_text(encoding="utf-8")
    pg = parse_per_game_table(html, season=1985).drop(columns=["pts_pg"])
    adv = parse_advanced_table(html, season=1985)
    st = parse_standings_table(html, season=1985)

    with pytest.raises(MissingRequiredFeaturesError) as exc_info:
        merge_season_tables(pg, None, adv, st)
    assert "pts_pg" in exc_info.value.missing_columns


def test_http_client_retries_rate_limits_and_never_returns_int() -> None:
    sleeps: list[float] = []
    clock = [10.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    # Transient 429 -> 503 -> 200 success
    transport = _FakeTransport(
        [
            HttpResponse(status_code=429, text="Too Many Requests", headers={"Retry-After": "2"}),
            HttpResponse(status_code=503, text="Service Unavailable", headers={}),
            HttpResponse(status_code=200, text="<html>ok</html>", headers={}),
        ]
    )
    client = ResilientBrefHttpClient(
        transport=transport,
        max_retries=3,
        base_backoff_seconds=1.0,
        jitter_seconds=0.0,
        min_interval_seconds=0.5,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
        jitter_fn=lambda _: 0.0,
    )
    assert client.get_html("https://example.com/a") == "<html>ok</html>"
    assert len(transport.calls) == 3
    assert len(sleeps) >= 2

    # Persistent 403 raises BrefRateLimitError (never returns int)
    t403 = _FakeTransport(
        [HttpResponse(status_code=403, text="Forbidden", headers={}) for _ in range(3)]
    )
    c403 = ResilientBrefHttpClient(
        transport=t403,
        max_retries=2,
        min_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        jitter_fn=lambda _: 0.0,
    )
    with pytest.raises(BrefRateLimitError) as rl_err:
        c403.get_html("https://example.com/blocked")
    assert rl_err.value.status_code == 403

    # Non-retryable 404 raises BrefFetchError immediately
    t404 = _FakeTransport([HttpResponse(status_code=404, text="Not Found", headers={})])
    c404 = ResilientBrefHttpClient(
        transport=t404,
        max_retries=3,
        min_interval_seconds=0.0,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(BrefFetchError) as fetch_err:
        c404.get_html("https://example.com/missing")
    assert fetch_err.value.status_code == 404
    assert len(t404.calls) == 1


def test_bref_client_end_to_end_and_bronze_archival(fixtures_dir: Path) -> None:
    base = "https://www.basketball-reference.com"
    responses = {
        f"{base}/leagues/NBA_2025_per_game.html": HttpResponse(
            200, (fixtures_dir / "per_game_2025.html").read_text(encoding="utf-8"), {}
        ),
        f"{base}/leagues/NBA_2025_totals.html": HttpResponse(
            200, (fixtures_dir / "totals_2025_with_trpdbl.html").read_text(encoding="utf-8"), {}
        ),
        f"{base}/leagues/NBA_2025_advanced.html": HttpResponse(
            200, (fixtures_dir / "advanced_2025.html").read_text(encoding="utf-8"), {}
        ),
        f"{base}/leagues/NBA_2025_standings.html": HttpResponse(
            200, (fixtures_dir / "standings_2025.html").read_text(encoding="utf-8"), {}
        ),
    }
    writer = _RecordingBronzeWriter()
    http = ResilientBrefHttpClient(
        transport=_FakeTransport(responses),
        min_interval_seconds=0.0,
        sleep_fn=lambda _: None,
    )
    client = BasketballReferenceClient(http_client=http, bronze_writer=writer)
    snap_date = date(2025, 4, 15)
    df = client.fetch_season_stats(2025, snapshot_date=snap_date)

    # All 22 features present
    assert all(col in df.columns for col in FEATURE_COLUMNS)
    # Traded player Fox consolidated to TOT with weighted win_pct and max gt=82
    fox = df.loc[df["player_id"] == "foxde01"].iloc[0]
    assert fox["team"] == "TOT"
    assert fox["gt"] == 82
    expected_fox_wp = round((45 * round(40 / 82, 3) + 17 * round(34 / 82, 3)) / 62, 3)
    assert fox["win_pct"] == pytest.approx(expected_fox_wp)

    # Bronze HTML archived as gzipped bytes under canonical path
    expected_path = build_bronze_html_path(2025, snap_date, "per_game")
    assert expected_path == "bronze_html/2025/2025-04-15/per_game.html.gz"
    assert expected_path in writer.objects
    raw_bytes, content_type = writer.objects[expected_path]
    assert content_type == "application/gzip"
    assert "Shai Gilgeous-Alexander" in gzip.decompress(raw_bytes).decode("utf-8")
