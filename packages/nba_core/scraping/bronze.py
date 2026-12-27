"""Bronze raw HTML archival helpers for `bronze_html/{YYYY}/{YYYY-MM-DD}/{page}.html.gz`."""

from __future__ import annotations

import gzip
import re
from datetime import date
from typing import Protocol

from nba_core.contracts.constants import BRONZE_HTML_PREFIX

_SAFE_PAGE_RE = re.compile(r"[^a-z0-9_-]+")


class BronzeHtmlWriter(Protocol):
    """Storage-agnostic writer protocol for archiving raw Basketball Reference HTML."""

    def write(self, path: str, payload: bytes, content_type: str = "application/gzip") -> None:
        """Persist gzip-compressed raw HTML bytes at the target object path."""
        ...


def build_bronze_html_path(
    season: int,
    snapshot_date: date,
    page: str,
    prefix: str = BRONZE_HTML_PREFIX,
) -> str:
    """Build the canonical GCS object path for archived raw HTML.

    Format: ``bronze_html/{YYYY}/{YYYY-MM-DD}/{page}.html.gz``.
    """
    normalized_page = _SAFE_PAGE_RE.sub("_", page.strip().lower()).strip("_")
    if not normalized_page:
        raise ValueError("page must contain at least one alphanumeric character")
    clean_prefix = prefix.strip("/")
    return f"{clean_prefix}/{season}/{snapshot_date.isoformat()}/{normalized_page}.html.gz"


def compress_html_gzip(html: str, compresslevel: int = 6) -> bytes:
    """Compress UTF-8 HTML text into gzip bytes for bronze archival."""
    return gzip.compress(html.encode("utf-8"), compresslevel=compresslevel)
