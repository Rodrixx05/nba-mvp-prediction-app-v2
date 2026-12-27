"""Resilient HTTP client with injectable transport, rate limiting, and typed errors."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import cloudscraper
import requests

from nba_core.scraping.exceptions import BrefFetchError, BrefRateLimitError

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({403, 429, 500, 502, 503, 504})
RATE_LIMIT_STATUS_CODES: frozenset[int] = frozenset({403, 429})

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass(frozen=True)
class HttpResponse:
    """Minimal immutable HTTP response returned by an ``HttpTransport``."""

    status_code: int
    text: str
    headers: Mapping[str, str]


class HttpTransport(Protocol):
    """Injectable transport protocol enabling 100% offline unit testing."""

    def get(
        self,
        url: str,
        *,
        timeout: float,
        headers: Mapping[str, str],
    ) -> HttpResponse:
        """Perform an HTTP GET request and return an ``HttpResponse``."""
        ...


class CloudscraperTransport:
    """Default transport backed by ``cloudscraper`` with ``requests`` compatibility."""

    def __init__(self) -> None:
        self._session: requests.Session | None = None

    def _get_session(self) -> requests.Session:
        if self._session is None:
            session: requests.Session = cloudscraper.create_scraper()
            self._session = session
        return self._session

    def get(
        self,
        url: str,
        *,
        timeout: float,
        headers: Mapping[str, str],
    ) -> HttpResponse:
        response = self._get_session().get(url, timeout=timeout, headers=dict(headers))
        return HttpResponse(
            status_code=int(response.status_code),
            text=str(response.text),
            headers=dict(response.headers),
        )


def _parse_retry_after(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                parsed = float(value.strip())
            except ValueError:
                return None
            return max(parsed, 0.0)
    return None


def _default_jitter(max_jitter: float) -> float:
    if max_jitter <= 0.0:
        return 0.0
    return (secrets.randbelow(10_000) / 10_000.0) * max_jitter


class ResilientBrefHttpClient:
    """HTTP client enforcing timeouts, rate limiting, exponential backoff, and typed errors.

    Never returns raw integer HTTP status codes on failure; raises
    ``BrefRateLimitError`` or ``BrefFetchError`` instead (ADR-008).
    """

    def __init__(
        self,
        transport: HttpTransport | None = None,
        *,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.5,
        max_backoff_seconds: float = 30.0,
        jitter_seconds: float = 0.5,
        min_interval_seconds: float = 3.2,
        headers: Mapping[str, str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] = _default_jitter,
    ) -> None:
        self._transport: HttpTransport = (
            transport if transport is not None else CloudscraperTransport()
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.jitter_seconds = jitter_seconds
        self.min_interval_seconds = min_interval_seconds
        self.headers: dict[str, str] = dict(DEFAULT_HEADERS if headers is None else headers)
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._jitter = jitter_fn
        self._last_request_ts: float | None = None

    def _respect_rate_limit(self) -> None:
        if self.min_interval_seconds <= 0.0 or self._last_request_ts is None:
            return
        elapsed = self._monotonic() - self._last_request_ts
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0.0:
            self._sleep(remaining)

    def _compute_backoff(self, attempt: int, retry_after: float | None) -> float:
        exp_delay = min(
            self.base_backoff_seconds * (2.0**attempt),
            self.max_backoff_seconds,
        )
        base_delay = max(exp_delay, retry_after) if retry_after is not None else exp_delay
        return base_delay + self._jitter(self.jitter_seconds)

    def get_html(self, url: str) -> str:
        """Fetch HTML text from ``url`` with retries and rate limiting."""
        last_error: BrefFetchError | None = None

        for attempt in range(self.max_retries + 1):
            self._respect_rate_limit()
            self._last_request_ts = self._monotonic()

            try:
                response = self._transport.get(
                    url,
                    timeout=self.timeout_seconds,
                    headers=self.headers,
                )
            except (requests.RequestException, TimeoutError, OSError) as exc:
                last_error = BrefFetchError(url=url, message=f"Transport error: {exc}")
                if attempt < self.max_retries:
                    self._sleep(self._compute_backoff(attempt, None))
                    continue
                raise last_error from exc

            status = int(response.status_code)
            if 200 <= status < 300:
                return response.text

            retry_after = _parse_retry_after(response.headers)
            if status in RATE_LIMIT_STATUS_CODES:
                last_error = BrefRateLimitError(
                    url=url,
                    status_code=status,
                    retry_after=retry_after,
                )
            else:
                last_error = BrefFetchError(url=url, status_code=status)

            if status in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._sleep(self._compute_backoff(attempt, retry_after))
                continue

            raise last_error

        if last_error is not None:
            raise last_error
        raise BrefFetchError(url=url, message="Exhausted retries without response")
