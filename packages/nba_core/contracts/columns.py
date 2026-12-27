"""Canonical column mapping between legacy SQL (UPPER/#), Basketball Reference, and V2."""

from __future__ import annotations

import re
from typing import Final

# Legacy SQL columns dropped during migration (redundant or unstable positional index)
LEGACY_DROPPED_COLUMNS: Final[frozenset[str]] = frozenset({"SEASON", "RK"})

# Legacy UPPER/# -> V2 snake_case (6 context + 22 ML features + 24 extra stats)
LEGACY_TO_V2_COLUMNS: Final[dict[str, str]] = {
    # 6 context columns
    "TM": "team",
    "POS": "pos",
    "AGE": "age",
    "G": "g",
    "GS": "gs",
    "GT": "gt",
    # 22 ML features
    "MP_PG": "mp_pg",
    "FG_PG": "fg_pg",
    "2P_PG": "fg2_pg",
    "FT_PG": "ft_pg",
    "FTA_PG": "fta_pg",
    "TRB_PG": "trb_pg",
    "AST_PG": "ast_pg",
    "STL_PG": "stl_pg",
    "BLK_PG": "blk_pg",
    "TOV_PG": "tov_pg",
    "PTS_PG": "pts_pg",
    "#GS": "gs_pct",
    "PER": "per",
    "USG#": "usg_pct",
    "OWS": "ows",
    "DWS": "dws",
    "WS": "ws",
    "WS/48": "ws_per_48",
    "BPM": "bpm",
    "VORP": "vorp",
    "#W": "win_pct",
    "#G": "games_pct",
    # 24 extra stats stored in extra_stats JSON
    "FGA_PG": "fga_pg",
    "FG#": "fg_pct",
    "3P_PG": "fg3_pg",
    "3PA_PG": "fg3a_pg",
    "3P#": "fg3_pct",
    "2PA_PG": "fg2a_pg",
    "2P#": "fg2_pct",
    "EFG#": "efg_pct",
    "FT#": "ft_pct",
    "ORB_PG": "orb_pg",
    "DRB_PG": "drb_pg",
    "PF_PG": "pf_pg",
    "TS#": "ts_pct",
    "3PAR": "fg3a_rate",
    "FTR": "fta_rate",
    "ORB#": "orb_pct",
    "DRB#": "drb_pct",
    "TRB#": "trb_pct",
    "AST#": "ast_pct",
    "STL#": "stl_pct",
    "BLK#": "blk_pct",
    "TOV#": "tov_pct",
    "OBPM": "obpm",
    "DBPM": "dbpm",
    # Known ephemeral BR columns (2025)
    "TRP-DBL": "trp_dbl",
    "TRP-DBL_RANK": "trp_dbl_rank",
}

V2_TO_LEGACY_COLUMNS: Final[dict[str, str]] = {
    v2: legacy for legacy, v2 in LEGACY_TO_V2_COLUMNS.items()
}

# Basketball Reference raw table headers -> V2 snake_case (after table suffixing where applicable)
BREF_PER_GAME_TO_V2: Final[dict[str, str]] = {
    "Tm": "team",
    "Team": "team",
    "Pos": "pos",
    "Age": "age",
    "G": "g",
    "GS": "gs",
    "MP": "mp_pg",
    "FG": "fg_pg",
    "FGA": "fga_pg",
    "FG%": "fg_pct",
    "3P": "fg3_pg",
    "3PA": "fg3a_pg",
    "3P%": "fg3_pct",
    "2P": "fg2_pg",
    "2PA": "fg2a_pg",
    "2P%": "fg2_pct",
    "eFG%": "efg_pct",
    "FT": "ft_pg",
    "FTA": "fta_pg",
    "FT%": "ft_pct",
    "ORB": "orb_pg",
    "DRB": "drb_pg",
    "TRB": "trb_pg",
    "AST": "ast_pg",
    "STL": "stl_pg",
    "BLK": "blk_pg",
    "TOV": "tov_pg",
    "PF": "pf_pg",
    "PTS": "pts_pg",
}

BREF_ADVANCED_TO_V2: Final[dict[str, str]] = {
    "PER": "per",
    "TS%": "ts_pct",
    "3PAr": "fg3a_rate",
    "FTr": "fta_rate",
    "ORB%": "orb_pct",
    "DRB%": "drb_pct",
    "TRB%": "trb_pct",
    "AST%": "ast_pct",
    "STL%": "stl_pct",
    "BLK%": "blk_pct",
    "TOV%": "tov_pct",
    "USG%": "usg_pct",
    "OWS": "ows",
    "DWS": "dws",
    "WS": "ws",
    "WS/48": "ws_per_48",
    "OBPM": "obpm",
    "DBPM": "dbpm",
    "BPM": "bpm",
    "VORP": "vorp",
}

# Advanced rate columns in BR that arrive on [0, 100] scale and must be divided by 100.
# Note: TS% already arrives on [0, 1] in BR and MUST NOT be divided by 100.
BREF_PERCENT_SCALE_100_COLUMNS: Final[tuple[str, ...]] = (
    "orb_pct",
    "drb_pct",
    "trb_pct",
    "ast_pct",
    "stl_pct",
    "blk_pct",
    "tov_pct",
    "usg_pct",
)

_NON_ALNUM_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_MULTI_UNDERSCORE_RE: Final[re.Pattern[str]] = re.compile(r"_+")


def normalize_extra_column_name(raw_name: str) -> str:
    """Normalize a legacy SQL or Basketball Reference column name into canonical snake_case.

    Handles exact dictionary lookups first, then derived suffixes (`*_TOT`, `*_RANK`,
    `*_RANK_PG`, `*_RANK_TOT`), `#W_RANK`, `WS/48_RANK`, `TRP-DBL*`, and unknown future
    Basketball Reference columns without raising KeyError.
    """
    cleaned = raw_name.strip()
    upper = cleaned.upper()

    if upper in LEGACY_TO_V2_COLUMNS:
        return LEGACY_TO_V2_COLUMNS[upper]

    # Handle well-known rank/tot derived forms by translating their base prefix first
    for suffix in ("_RANK_PG", "_RANK_TOT", "_RANK", "_TOT"):
        if upper.endswith(suffix):
            base = upper[: -len(suffix)]
            if base in LEGACY_TO_V2_COLUMNS:
                return f"{LEGACY_TO_V2_COLUMNS[base]}{suffix.lower()}"
            if f"{base}_PG" in LEGACY_TO_V2_COLUMNS and suffix == "_TOT":
                mapped_pg = LEGACY_TO_V2_COLUMNS[f"{base}_PG"]
                return f"{mapped_pg.removesuffix('_pg')}_tot"
            normalized_base = _normalize_token(base)
            return f"{normalized_base}{suffix.lower()}"

    return _normalize_token(upper)


def _normalize_token(token: str) -> str:
    """Apply canonical symbol/prefix normalization to an uppercase column token."""
    text = token.strip()
    if text.startswith(("#", "%")):
        text = f"{text[1:]}_PCT"
    text = text.replace("/", "_PER_")
    text = text.replace("%", "_PCT").replace("#", "_PCT")
    text = text.replace("-", "_").replace(" ", "_")

    lowered = text.lower()
    if lowered == "3par":
        return "fg3a_rate"
    if lowered == "ftr":
        return "fta_rate"
    if lowered.startswith("3p"):
        lowered = f"fg3{lowered[2:]}"
    elif lowered.startswith("2p"):
        lowered = f"fg2{lowered[2:]}"

    lowered = _NON_ALNUM_RE.sub("_", lowered)
    lowered = _MULTI_UNDERSCORE_RE.sub("_", lowered).strip("_")
    return lowered
