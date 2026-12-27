"""Resilient, offline-testable Basketball Reference scraping package."""

from nba_core.scraping.bronze import (
    BronzeHtmlWriter,
    build_bronze_html_path,
    compress_html_gzip,
)
from nba_core.scraping.client import (
    BasketballReferenceClient,
    consolidate_multi_team_rows,
    merge_season_tables,
)
from nba_core.scraping.exceptions import (
    BrefFetchError,
    BrefParseError,
    BrefRateLimitError,
    BrefScrapingError,
    MissingRequiredFeaturesError,
)
from nba_core.scraping.http_client import (
    CloudscraperTransport,
    HttpResponse,
    HttpTransport,
    ResilientBrefHttpClient,
)
from nba_core.scraping.parsers import (
    build_extra_stats_series,
    extract_bref_player_id,
    normalize_team_code,
    parse_advanced_table,
    parse_mvp_awards_table,
    parse_per_game_table,
    parse_player_stats_table,
    parse_standings_table,
    parse_totals_table,
    strip_hof_asterisk,
    validate_required_features,
)

__all__ = [
    "BasketballReferenceClient",
    "BrefFetchError",
    "BrefParseError",
    "BrefRateLimitError",
    "BrefScrapingError",
    "BronzeHtmlWriter",
    "CloudscraperTransport",
    "HttpResponse",
    "HttpTransport",
    "MissingRequiredFeaturesError",
    "ResilientBrefHttpClient",
    "build_bronze_html_path",
    "build_extra_stats_series",
    "compress_html_gzip",
    "consolidate_multi_team_rows",
    "extract_bref_player_id",
    "merge_season_tables",
    "normalize_team_code",
    "parse_advanced_table",
    "parse_mvp_awards_table",
    "parse_per_game_table",
    "parse_player_stats_table",
    "parse_standings_table",
    "parse_totals_table",
    "strip_hof_asterisk",
    "validate_required_features",
]
