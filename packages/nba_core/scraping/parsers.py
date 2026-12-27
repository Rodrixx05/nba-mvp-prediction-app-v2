"""Parameterized HTML table parsers for Basketball Reference (ADR-001, ADR-005, ADR-008)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, Comment, Tag

from nba_core.contracts.columns import (
    BREF_ADVANCED_TO_V2,
    BREF_PER_GAME_TO_V2,
    BREF_PERCENT_SCALE_100_COLUMNS,
    normalize_extra_column_name,
)
from nba_core.contracts.constants import FEATURE_COLUMNS
from nba_core.scraping.exceptions import BrefParseError, MissingRequiredFeaturesError

_PLAYER_ID_HREF_RE = re.compile(r"/players/[a-z]/([a-z0-9]+)\.html")
_TEAM_ABBR_HREF_RE = re.compile(r"/teams/([A-Z]{2,3})/\d{4}\.html")
_MULTI_TEAM_RE = re.compile(r"^\d+TM$")
_IGNORED_PLAYER_COLUMNS = frozenset({"rk", "rank", "awards", "player", "name_display"})
_IDENTITY_COLUMNS = ("player_id", "player_name", "season", "team")
_NUMERIC_SKIP_COLUMNS = frozenset({"player_id", "player_name", "team", "pos"})

# Map BR team abbreviation aliases found on standings pages if needed
_TEAM_TEXT_FALLBACK_COLUMNS = ("team", "tm", "team_name")


def normalize_team_code(raw_team: str) -> str:
    """Normalize Basketball Reference multi-team markers (e.g. ``2TM``, ``3TM``) to ``TOT``."""
    cleaned = raw_team.strip().upper()
    if _MULTI_TEAM_RE.match(cleaned):
        return "TOT"
    return cleaned


def strip_hof_asterisk(raw_name: str) -> str:
    """Strip trailing Hall of Fame ``*`` markers exclusively from ``player_name``."""
    return raw_name.strip().rstrip("*").strip()


def extract_bref_player_id(cell: Tag) -> str | None:
    """Extract canonical ``bref_player_id`` from ``data-append-csv`` or ``<a href>`` fallback."""
    append_csv = cell.get("data-append-csv")
    if isinstance(append_csv, str) and append_csv.strip():
        return append_csv.strip()

    link = cell.find("a", href=True)
    if isinstance(link, Tag):
        href = link.get("href")
        if isinstance(href, str):
            match = _PLAYER_ID_HREF_RE.search(href)
            if match is not None:
                return match.group(1)
    return None


def _extract_header_labels(table: Tag) -> list[tuple[str, str]]:
    """Return ``(data_stat, header_label)`` pairs from the primary header row of a table."""
    thead = table.find("thead")
    if not isinstance(thead, Tag):
        return []
    header_rows = thead.find_all("tr")
    if not header_rows:
        return []
    # The last row in thead holds the actual column labels (skipping over_header rows)
    header_row = header_rows[-1]
    labels: list[tuple[str, str]] = []
    for cell in header_row.find_all(["th", "td"]):
        data_stat = cell.get("data-stat")
        stat_key = data_stat.strip() if isinstance(data_stat, str) else ""
        text = cell.get_text(" ", strip=True)
        labels.append((stat_key, text))
    return labels


def _parse_single_table_rows(
    table: Tag,
    *,
    require_player: bool,
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Extract raw row dictionaries and player identity metadata from a BR HTML table."""
    headers = _extract_header_labels(table)
    tbody = table.find("tbody")
    if not isinstance(tbody, Tag):
        return headers, []

    rows: list[dict[str, str]] = []
    for tr in tbody.find_all("tr"):
        classes = tr.get("class")
        class_list = classes if isinstance(classes, list) else []
        if "thead" in class_list or "over_header" in class_list or "stat_total" in class_list:
            continue

        cells = tr.find_all(["th", "td"])
        if not cells:
            continue

        record: dict[str, str] = {}
        player_id: str | None = None
        player_name: str | None = None
        team_abbr_from_href: str | None = None

        for idx, cell in enumerate(cells):
            data_stat_attr = cell.get("data-stat")
            if isinstance(data_stat_attr, str) and data_stat_attr.strip():
                col_key = data_stat_attr.strip()
            elif idx < len(headers) and headers[idx][1]:
                col_key = headers[idx][1]
            else:
                col_key = f"col_{idx}"

            if col_key in {"player", "name_display"}:
                extracted_id = extract_bref_player_id(cell)
                raw_name = cell.get_text(" ", strip=True)
                if extracted_id is not None:
                    player_id = extracted_id
                if raw_name:
                    player_name = strip_hof_asterisk(raw_name)
                continue

            header_label = headers[idx][1] if idx < len(headers) and headers[idx][1] else col_key
            if col_key.lower() in {"team", "team_id", "team_name_abbr", "team_name"} or (
                header_label.lower() in {"team", "tm", "team_name"}
            ):
                link = cell.find("a", href=True)
                if isinstance(link, Tag):
                    href = link.get("href")
                    if isinstance(href, str):
                        team_match = _TEAM_ABBR_HREF_RE.search(href)
                        if team_match is not None:
                            team_abbr_from_href = team_match.group(1).upper()

            record[header_label] = cell.get_text(" ", strip=True)
            # Also store under data-stat if distinct for callers that inspect it
            if col_key not in record and header_label != col_key:
                record[f"__stat__{col_key}"] = record[header_label]

        if require_player:
            if not player_id or not player_name:
                # Skip league average / divider rows without a player identity
                continue
            record["__player_id__"] = player_id
            record["__player_name__"] = player_name
        elif team_abbr_from_href is not None:
            record["__team_abbr__"] = team_abbr_from_href

        rows.append(record)

    return headers, rows


def _map_header_to_v2(
    raw_header: str,
    column_map: Mapping[str, str],
    *,
    totals_mode: bool = False,
) -> str | None:
    cleaned = raw_header.strip()
    lower = cleaned.lower()
    if lower in _IGNORED_PLAYER_COLUMNS or cleaned.startswith("__"):
        return None
    if cleaned in {"Team", "Tm"}:
        return "team"
    if totals_mode:
        if cleaned in {"Pos", "Age", "G", "GS"}:
            return BREF_PER_GAME_TO_V2[cleaned]
        if cleaned in {"MP", "FG", "FGA", "3P", "3PA", "2P", "2PA", "FT", "FTA", "ORB", "DRB"}:
            return normalize_extra_column_name(f"{cleaned}_TOT")
        if cleaned in {"TRB", "AST", "STL", "BLK", "TOV", "PF", "PTS"}:
            return normalize_extra_column_name(f"{cleaned}_TOT")
        if cleaned in {"FG%", "3P%", "2P%", "eFG%", "FT%"}:
            return BREF_PER_GAME_TO_V2[cleaned]
        return normalize_extra_column_name(cleaned)

    if cleaned in column_map:
        return column_map[cleaned]
    return normalize_extra_column_name(cleaned)


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if col in _NUMERIC_SKIP_COLUMNS or col == "season":
            continue
        result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def parse_player_stats_table(
    html: str,
    *,
    table_id: str,
    season: int,
    column_map: Mapping[str, str],
    url: str = "",
    totals_mode: bool = False,
    scale_percent_100: bool = False,
    drop_mp_prefix: bool = False,
    keep_context_cols: bool = True,
) -> pd.DataFrame:
    """Parameterized parser for ``per_game_stats``, ``totals_stats``, and ``advanced`` tables.

    Eliminates legacy triplicated scraping code while preserving canonical ``bref_player_id``,
    stripping HoF ``*`` exclusively from ``player_name``, normalizing ``r"\\d+TM" -> "TOT"``,
    and routing unknown/ephemeral columns (e.g. ``Trp-Dbl``) into normalized ``snake_case``.
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id=table_id)
    if not isinstance(table, Tag):
        raise BrefParseError(url=url, table_id=table_id)

    _, raw_rows = _parse_single_table_rows(table, require_player=True)
    if not raw_rows:
        raise BrefParseError(
            url=url,
            table_id=table_id,
            message=f"Table {table_id!r} in {url!r} contained zero player rows",
        )

    parsed_records: list[dict[str, Any]] = []
    for raw in raw_rows:
        rec: dict[str, Any] = {
            "player_id": raw["__player_id__"],
            "player_name": raw["__player_name__"],
            "season": int(season),
        }
        for key, value in raw.items():
            if key.startswith("__"):
                continue
            target_col = _map_header_to_v2(key, column_map, totals_mode=totals_mode)
            if target_col is None:
                continue
            if not keep_context_cols and target_col in {"pos", "age", "g", "gs"}:
                continue
            if target_col == "team":
                rec["team"] = normalize_team_code(value)
            elif target_col == "pos":
                rec["pos"] = value.strip() or None
            else:
                rec[target_col] = value.strip() if value.strip() != "" else np.nan
        if "team" not in rec or not rec["team"]:
            rec["team"] = "UNK"
        parsed_records.append(rec)

    df = pd.DataFrame(parsed_records)

    # Fix legacy bug: drop MP* columns strictly using the parsed DataFrame's own columns
    if drop_mp_prefix:
        mp_cols = [col for col in df.columns if col == "mp" or col.startswith("mp_")]
        if mp_cols:
            df = df.drop(columns=mp_cols)

    df = _coerce_numeric_columns(df)

    # Divide BR [0, 100] rate columns by 100; leave TS% untouched (already in [0, 1])
    if scale_percent_100:
        for col in BREF_PERCENT_SCALE_100_COLUMNS:
            if col in df.columns:
                df[col] = df[col] / 100.0

    # Ensure identity columns come first
    leading = [col for col in _IDENTITY_COLUMNS if col in df.columns]
    trailing = [col for col in df.columns if col not in leading]
    return df.loc[:, leading + trailing]


def parse_per_game_table(html: str, season: int, url: str = "") -> pd.DataFrame:
    """Parse ``<table id="per_game_stats">`` from Basketball Reference HTML."""
    df = parse_player_stats_table(
        html,
        table_id="per_game_stats",
        season=season,
        column_map=BREF_PER_GAME_TO_V2,
        url=url,
    )
    if "gs" in df.columns and "g" in df.columns:
        g_vals = pd.to_numeric(df["g"], errors="coerce").fillna(0.0)
        gs_vals = pd.to_numeric(df["gs"], errors="coerce").fillna(0.0)
        df["gs_pct"] = np.where(g_vals > 0.0, np.round(gs_vals / g_vals, 3), 0.0)
    return df


def parse_totals_table(html: str, season: int, url: str = "") -> pd.DataFrame:
    """Parse ``<table id="totals_stats">``, routing ephemeral columns like ``Trp-Dbl`` cleanly."""
    return parse_player_stats_table(
        html,
        table_id="totals_stats",
        season=season,
        column_map=BREF_PER_GAME_TO_V2,
        url=url,
        totals_mode=True,
        keep_context_cols=False,
    )


def parse_advanced_table(html: str, season: int, url: str = "") -> pd.DataFrame:
    """Parse ``<table id="advanced">``, dropping ``MP*`` autonomously and scaling rates."""
    return parse_player_stats_table(
        html,
        table_id="advanced",
        season=season,
        column_map=BREF_ADVANCED_TO_V2,
        url=url,
        scale_percent_100=True,
        drop_mp_prefix=True,
        keep_context_cols=False,
    )


def _find_expanded_standings_table(html: str) -> Tag | None:
    """Locate ``<table id="expanded_standings">`` inside HTML comments (BS4 4.12+ safe)."""
    soup = BeautifulSoup(html, "lxml")

    # Search comments first (Basketball Reference wraps expanded_standings in HTML comments).
    # Fixes legacy bugs: uses `string=` (BS4 4.12+) and `"expanded_standings" in comment`
    # instead of `comment.find("expanded_standings") > 0` (which missed index 0).
    for node in soup.find_all(string=lambda t: isinstance(t, Comment)):
        comment_text = str(node)
        if "expanded_standings" in comment_text:
            comment_soup = BeautifulSoup(comment_text, "lxml")
            table = comment_soup.find("table", id="expanded_standings")
            if isinstance(table, Tag):
                return table

    # Fallback if the table is directly uncommented in the DOM
    direct = soup.find("table", id="expanded_standings")
    return direct if isinstance(direct, Tag) else None


def parse_standings_table(html: str, season: int, url: str = "") -> pd.DataFrame:
    """Parse commented ``<table id="expanded_standings">`` and compute ``win_pct`` and ``gt``."""
    table = _find_expanded_standings_table(html)
    if table is None:
        raise BrefParseError(url=url, table_id="expanded_standings")

    _, raw_rows = _parse_single_table_rows(table, require_player=False)
    if not raw_rows:
        raise BrefParseError(
            url=url,
            table_id="expanded_standings",
            message=f"Table 'expanded_standings' in {url!r} contained zero team rows",
        )

    records: list[dict[str, Any]] = []
    for raw in raw_rows:
        team_abbr = raw.get("__team_abbr__")
        if not team_abbr:
            for candidate in _TEAM_TEXT_FALLBACK_COLUMNS:
                for key, val in raw.items():
                    if key.lower() == candidate and val.strip():
                        team_abbr = val.strip().upper()[:3]
                        break
                if team_abbr:
                    break

        overall = raw.get("Overall") or raw.get("__stat__Overall") or raw.get("__stat__overall")
        wins: int | None = None
        losses: int | None = None
        if overall and "-" in overall:
            parts = overall.split("-", maxsplit=1)
            try:
                wins = int(parts[0].strip())
                losses = int(parts[1].strip())
            except ValueError:
                wins = None
                losses = None
        else:
            raw_w = raw.get("W") or raw.get("__stat__wins")
            raw_l = raw.get("L") or raw.get("__stat__losses")
            if raw_w and raw_l:
                try:
                    wins = int(float(raw_w))
                    losses = int(float(raw_l))
                except ValueError:
                    wins = None
                    losses = None

        if not team_abbr or wins is None or losses is None:
            continue

        gt = wins + losses
        win_pct = round(wins / gt, 3) if gt > 0 else 0.0
        records.append(
            {
                "season": int(season),
                "team": normalize_team_code(team_abbr),
                "wins": wins,
                "losses": losses,
                "gt": gt,
                "win_pct": win_pct,
            }
        )

    if not records:
        raise BrefParseError(
            url=url,
            table_id="expanded_standings",
            message=f"No valid team W-L records found in 'expanded_standings' for season {season}",
        )
    return pd.DataFrame(records)


def _empty_mvp_awards_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": pd.Series(dtype="int64"),
            "player_id": pd.Series(dtype="object"),
            "player_name": pd.Series(dtype="object"),
            "team": pd.Series(dtype="object"),
            "votes_won": pd.Series(dtype="float64"),
            "max_votes": pd.Series(dtype="int64"),
            "share": pd.Series(dtype="float64"),
            "is_mvp_winner": pd.Series(dtype="bool"),
        }
    )


def _parse_float_safe(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_mvp_awards_table(html: str, season: int, url: str = "") -> pd.DataFrame:
    """Parse ``awards_{year}.html#mvp``.

    Safely returns an empty typed DataFrame when ``#mvp`` is absent or unpublished
    (no ``IntCastingNaNError``).
    """
    _ = url
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id="mvp")
    if not isinstance(table, Tag):
        return _empty_mvp_awards_df()

    _, raw_rows = _parse_single_table_rows(table, require_player=True)
    if not raw_rows:
        return _empty_mvp_awards_df()

    records: list[dict[str, Any]] = []
    for raw in raw_rows:
        votes_won = _parse_float_safe(
            raw.get("Pts Won") or raw.get("__stat__points_won") or raw.get("points_won")
        )
        max_votes_raw = _parse_float_safe(
            raw.get("Pts Max") or raw.get("__stat__points_max") or raw.get("points_max")
        )
        share_raw = _parse_float_safe(
            raw.get("Share") or raw.get("__stat__award_share") or raw.get("award_share")
        )
        rank_text = (raw.get("Rank") or raw.get("__stat__rank") or "").strip().upper()
        team_raw = raw.get("Tm") or raw.get("Team") or raw.get("__stat__team_id") or "UNK"

        if votes_won is None or max_votes_raw is None or max_votes_raw <= 0:
            continue

        share = share_raw if share_raw is not None else round(votes_won / max_votes_raw, 3)
        records.append(
            {
                "season": int(season),
                "player_id": raw["__player_id__"],
                "player_name": raw["__player_name__"],
                "team": normalize_team_code(team_raw),
                "votes_won": float(votes_won),
                "max_votes": round(max_votes_raw),
                "share": float(np.clip(share, 0.0, 1.0)),
                "is_mvp_winner": rank_text in {"1", "1T"},
            }
        )

    if not records:
        return _empty_mvp_awards_df()

    df = pd.DataFrame(records)
    # If Rank column did not explicitly mark the winner, mark highest votes_won row(s)
    if not df["is_mvp_winner"].any():
        max_won = float(df["votes_won"].max())
        df["is_mvp_winner"] = df["votes_won"] == max_won

    return df.astype(
        {
            "season": "int64",
            "player_id": "object",
            "player_name": "object",
            "team": "object",
            "votes_won": "float64",
            "max_votes": "int64",
            "share": "float64",
            "is_mvp_winner": "bool",
        }
    )


def validate_required_features(df: pd.DataFrame) -> None:
    """Abort with ``MissingRequiredFeaturesError`` if any of the 22 ML features is missing."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise MissingRequiredFeaturesError(missing_columns=missing)


def build_extra_stats_series(
    df: pd.DataFrame,
    excluded_columns: frozenset[str],
) -> list[dict[str, Any]]:
    """Collect unknown/non-core columns into JSON-serializable ``extra_stats`` dictionaries."""
    extra_cols = [col for col in df.columns if col not in excluded_columns]
    if not extra_cols:
        return [{} for _ in range(len(df))]

    result: list[dict[str, Any]] = []
    for row in df.loc[:, extra_cols].to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for key, value in row.items():
            if pd.isna(value):
                continue
            if isinstance(value, (np.integer,)):
                clean[str(key)] = int(value)
            elif isinstance(value, (np.floating,)):
                clean[str(key)] = float(value)
            else:
                clean[str(key)] = value
        result.append(clean)
    return result
