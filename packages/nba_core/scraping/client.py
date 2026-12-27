"""Unified Basketball Reference scraping client with vectorized multi-team consolidation."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from nba_core.contracts.constants import CONTEXT_COLUMNS, FEATURE_COLUMNS
from nba_core.scraping.bronze import (
    BronzeHtmlWriter,
    build_bronze_html_path,
    compress_html_gzip,
)
from nba_core.scraping.http_client import ResilientBrefHttpClient
from nba_core.scraping.parsers import (
    build_extra_stats_series,
    parse_advanced_table,
    parse_mvp_awards_table,
    parse_per_game_table,
    parse_standings_table,
    parse_totals_table,
    validate_required_features,
)

BASE_URL = "https://www.basketball-reference.com"
_CORE_NON_EXTRA_COLUMNS = frozenset(
    {
        "player_id",
        "player_name",
        "season",
        *CONTEXT_COLUMNS,
        *FEATURE_COLUMNS,
        "extra_stats",
    }
)


def consolidate_multi_team_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Consolidate multi-team stints vectorized by ``(player_id, season)`` (zero ``df.apply``).

    Preserves the ``TOT`` aggregate row when present, computing:
    - ``win_pct = round(sum(G_i * win_pct_i) / G_tot, 3)`` with ``G_tot == 0`` guard
    - ``gt = max(GT_i)`` across all team stints
    - ``gs_pct = round(gs / g, 3)`` with ``g == 0`` guard
    - ``games_pct = round(g / gt, 3)`` with ``gt == 0`` guard
    """
    working = df.copy()
    is_tot = working["team"].astype(str).str.upper() == "TOT"
    stints = working.loc[~is_tot].copy()
    tot_rows = working.loc[is_tot].copy()

    if not stints.empty:
        stint_g = pd.to_numeric(stints["g"], errors="coerce").fillna(0.0)
        stint_win_pct = pd.to_numeric(stints["win_pct"], errors="coerce").fillna(0.0)
        stint_gt = pd.to_numeric(stints["gt"], errors="coerce").fillna(0.0)

        stints["_weighted_win"] = stint_g * stint_win_pct
        stints["_stint_g"] = stint_g
        stints["_stint_gt"] = stint_gt

        agg = stints.groupby(["player_id", "season"], as_index=False).agg(
            _weighted_win_sum=("_weighted_win", "sum"),
            _g_sum=("_stint_g", "sum"),
            _gt_max=("_stint_gt", "max"),
        )
        agg["_tot_win_pct"] = np.where(
            agg["_g_sum"] > 0.0,
            np.round(agg["_weighted_win_sum"] / agg["_g_sum"], 3),
            0.0,
        )

        if not tot_rows.empty:
            tot_rows = tot_rows.merge(
                agg[["player_id", "season", "_tot_win_pct", "_gt_max"]],
                on=["player_id", "season"],
                how="left",
                validate="one_to_one",
            )
            has_weighted = tot_rows["_tot_win_pct"].notna()
            tot_rows.loc[has_weighted, "win_pct"] = tot_rows.loc[has_weighted, "_tot_win_pct"]
            has_gt = tot_rows["_gt_max"].notna()
            tot_rows.loc[has_gt, "gt"] = tot_rows.loc[has_gt, "_gt_max"]
            tot_rows = tot_rows.drop(columns=["_tot_win_pct", "_gt_max"])

    # Keep TOT row when it exists; otherwise keep single-team stint row(s)
    if not tot_rows.empty:
        tot_keys = tot_rows[["player_id", "season"]].drop_duplicates().assign(_has_tot=True)
        non_tot_keep = (
            working.loc[~is_tot]
            .merge(tot_keys, on=["player_id", "season"], how="left")
            .loc[lambda frame: frame["_has_tot"].isna()]
            .drop(columns=["_has_tot"])
        )
        consolidated = pd.concat([tot_rows, non_tot_keep], ignore_index=True)
    else:
        consolidated = working.reset_index(drop=True)

    # Recompute derived percentages vectorially with zero-division guards
    g_vals = pd.to_numeric(consolidated["g"], errors="coerce").fillna(0.0)
    gs_vals = pd.to_numeric(consolidated["gs"], errors="coerce").fillna(0.0)
    gt_vals = pd.to_numeric(consolidated["gt"], errors="coerce").fillna(0.0)

    consolidated["gs_pct"] = np.where(g_vals > 0.0, np.round(gs_vals / g_vals, 3), 0.0)
    consolidated["games_pct"] = np.where(gt_vals > 0.0, np.round(g_vals / gt_vals, 3), 0.0)

    return consolidated.sort_values(["season", "player_id"]).reset_index(drop=True)


def merge_season_tables(
    per_game: pd.DataFrame,
    totals: pd.DataFrame | None,
    advanced: pd.DataFrame,
    standings: pd.DataFrame,
) -> pd.DataFrame:
    """Merge BR season tables strictly on ``(player_id, season, team)`` with ``one_to_one`` check.

    Attaches team standings (``win_pct``, ``gt``), consolidates multi-team players vectorially,
    collects non-core/ephemeral columns (e.g. ``trp_dbl``) into ``extra_stats``, and enforces
    presence of all 22 canonical ML features.
    """
    join_keys = ["player_id", "season", "team"]
    merged = per_game.copy()

    if totals is not None:
        tot_cols = [
            col
            for col in totals.columns
            if col not in {"player_name"} and (col in join_keys or col not in merged.columns)
        ]
        merged = merged.merge(
            totals.loc[:, tot_cols],
            on=join_keys,
            how="inner",
            validate="one_to_one",
        )

    adv_cols = [
        col
        for col in advanced.columns
        if col not in {"player_name"} and (col in join_keys or col not in merged.columns)
    ]
    merged = merged.merge(
        advanced.loc[:, adv_cols],
        on=join_keys,
        how="inner",
        validate="one_to_one",
    )

    standings_cols = ["season", "team", "win_pct", "gt"]
    merged = merged.merge(
        standings.loc[:, standings_cols],
        on=["season", "team"],
        how="left",
        validate="many_to_one",
    )

    consolidated = consolidate_multi_team_rows(merged)
    validate_required_features(consolidated)
    consolidated["extra_stats"] = pd.Series(
        build_extra_stats_series(
            consolidated,
            excluded_columns=_CORE_NON_EXTRA_COLUMNS,
        ),
        index=consolidated.index,
        dtype="object",
    )
    return consolidated


class BasketballReferenceClient:
    """High-level client orchestrating resilient fetching, bronze archival, and parsing."""

    def __init__(
        self,
        http_client: ResilientBrefHttpClient | None = None,
        bronze_writer: BronzeHtmlWriter | None = None,
        base_url: str = BASE_URL,
    ) -> None:
        self._http = http_client if http_client is not None else ResilientBrefHttpClient()
        self._bronze_writer = bronze_writer
        self.base_url = base_url.rstrip("/")

    def _fetch_and_archive(
        self,
        *,
        season: int,
        snapshot_date: date | None,
        page: str,
        path: str,
    ) -> tuple[str, str]:
        url = f"{self.base_url}{path}"
        html = self._http.get_html(url)
        if self._bronze_writer is not None and snapshot_date is not None:
            object_path = build_bronze_html_path(
                season=season, snapshot_date=snapshot_date, page=page
            )
            self._bronze_writer.write(object_path, compress_html_gzip(html))
        return url, html

    def fetch_season_stats(
        self,
        season: int,
        *,
        snapshot_date: date | None = None,
        include_totals: bool = True,
    ) -> pd.DataFrame:
        """Fetch, archive, merge, and consolidate player statistics for ``season``."""
        pg_url, pg_html = self._fetch_and_archive(
            season=season,
            snapshot_date=snapshot_date,
            page="per_game",
            path=f"/leagues/NBA_{season}_per_game.html",
        )
        per_game_df = parse_per_game_table(pg_html, season=season, url=pg_url)

        totals_df: pd.DataFrame | None = None
        if include_totals:
            tot_url, tot_html = self._fetch_and_archive(
                season=season,
                snapshot_date=snapshot_date,
                page="totals",
                path=f"/leagues/NBA_{season}_totals.html",
            )
            totals_df = parse_totals_table(tot_html, season=season, url=tot_url)

        adv_url, adv_html = self._fetch_and_archive(
            season=season,
            snapshot_date=snapshot_date,
            page="advanced",
            path=f"/leagues/NBA_{season}_advanced.html",
        )
        advanced_df = parse_advanced_table(adv_html, season=season, url=adv_url)

        st_url, st_html = self._fetch_and_archive(
            season=season,
            snapshot_date=snapshot_date,
            page="standings",
            path=f"/leagues/NBA_{season}_standings.html",
        )
        standings_df = parse_standings_table(st_html, season=season, url=st_url)

        return merge_season_tables(per_game_df, totals_df, advanced_df, standings_df)

    def fetch_mvp_awards(
        self,
        season: int,
        *,
        snapshot_date: date | None = None,
    ) -> pd.DataFrame:
        """Fetch, archive, and parse official MVP voting results for ``season``."""
        url, html = self._fetch_and_archive(
            season=season,
            snapshot_date=snapshot_date,
            page="awards",
            path=f"/awards/awards_{season}.html",
        )
        return parse_mvp_awards_table(html, season=season, url=url)
