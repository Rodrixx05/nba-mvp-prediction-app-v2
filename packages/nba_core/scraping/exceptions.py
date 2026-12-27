"""Typed exceptions for Basketball Reference scraping and contract validation."""

from __future__ import annotations

from collections.abc import Sequence


class BrefScrapingError(Exception):
    """Base exception for all Basketball Reference scraping errors."""


class BrefFetchError(BrefScrapingError):
    """Raised when fetching a Basketball Reference URL fails with an HTTP or transport error."""

    def __init__(
        self,
        url: str,
        status_code: int | None = None,
        message: str | None = None,
    ) -> None:
        self.url = url
        self.status_code = status_code
        detail = message or f"Failed to fetch {url!r}"
        if status_code is not None:
            detail = f"{detail} (HTTP {status_code})"
        super().__init__(detail)


class BrefRateLimitError(BrefFetchError):
    """Raised when Basketball Reference returns HTTP 429 or persistent 403 throttling."""

    def __init__(
        self,
        url: str,
        status_code: int = 429,
        retry_after: float | None = None,
        message: str | None = None,
    ) -> None:
        self.retry_after = retry_after
        detail = message or f"Rate limited fetching {url!r}"
        if retry_after is not None:
            detail = f"{detail} (retry_after={retry_after:.1f}s)"
        super().__init__(url=url, status_code=status_code, message=detail)


class BrefParseError(BrefScrapingError):
    """Raised when an expected Basketball Reference HTML table cannot be parsed."""

    def __init__(
        self,
        url: str,
        table_id: str,
        message: str | None = None,
    ) -> None:
        self.url = url
        self.table_id = table_id
        detail = message or f"Could not find or parse table {table_id!r} in {url!r}"
        super().__init__(detail)


class MissingRequiredFeaturesError(BrefScrapingError):
    """Raised when one or more of the 22 canonical ML features are missing after parsing."""

    def __init__(
        self,
        missing_columns: Sequence[str],
        message: str | None = None,
    ) -> None:
        self.missing_columns: tuple[str, ...] = tuple(missing_columns)
        cols_display = ", ".join(self.missing_columns)
        detail = message or f"Missing required ML feature columns: [{cols_display}]"
        super().__init__(detail)
