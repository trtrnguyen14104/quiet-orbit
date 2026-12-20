import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import NamedTuple

import httpx
from bs4 import BeautifulSoup
from bs4.exceptions import ParserRejectedMarkup

from src.models import Article


_ORIGIN = "https://support.optisigns.com"
_YOUTUBE_ID = 360051014713
_MIN_ARTICLES = 30
_MAX_ATTEMPTS = 3
_RETRY_BUDGET = 60
_TIMEOUT = httpx.Timeout(20, connect=5)
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.,][0-9]+)?)?"
    r"(?:Z|[+-][0-9]{2}:?[0-5][0-9])"
)


class ZendeskError(RuntimeError):
    """Raised when retrieval is incomplete or the collection fails a requirement."""


class InvalidArticle(NamedTuple):
    article_id: int | None
    reason: str


def _text(row: dict, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty {field}")
    return value


def _article_id(row: object) -> int | None:
    value = row.get("id") if isinstance(row, dict) else None
    return value if type(value) is int and value > 0 else None


def _body_html(row: dict) -> str:
    html = _text(row, "body")
    try:
        text = BeautifulSoup(html, "html.parser").get_text(strip=True)
    except ParserRejectedMarkup:
        raise ValueError("Invalid body HTML") from None
    if not text:
        raise ValueError("Empty body text")
    return html


def _parse_article(row: object, locale: str) -> Article:
    if not isinstance(row, dict):
        raise ValueError("Expected an article object")
    article_id = _article_id(row)
    if article_id is None:
        raise ValueError("Invalid id")
    if row.get("draft", False) is not False:
        raise ValueError("Draft or invalid draft flag")
    if "locale" in row and _text(row, "locale").lower() != locale:
        raise ValueError("Unexpected locale")

    source_url = _text(row, "html_url")
    prefix = f"{_ORIGIN}/hc/{locale}/articles/{article_id}"
    if not re.fullmatch(re.escape(prefix) + r"(?:-[^/\\?#\s]+)?", source_url):
        raise ValueError("Invalid html_url")

    timestamp = _text(row, "updated_at")
    if not _TIMESTAMP.fullmatch(timestamp):
        raise ValueError("Invalid or timezone-naive updated_at")
    try:
        updated_at = datetime.fromisoformat(timestamp).astimezone(UTC)
    except (ValueError, OverflowError):
        raise ValueError("Invalid updated_at") from None

    return Article(
        id=article_id,
        title=_text(row, "title"),
        body_html=_body_html(row),
        source_url=source_url,
        updated_at=updated_at,
    )


def _retry_delay(header: str | None, attempt: int) -> float:
    backoff = 2 ** (attempt - 1)
    if not header:
        return backoff
    if re.fullmatch(r"[0-9]+", header.strip()):
        return float(header)
    try:
        until = parsedate_to_datetime(header)
        return max(0, (until - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return backoff


def _decode(response: httpx.Response, context: str) -> dict:
    media_type = response.headers.get("Content-Type", "").partition(";")[0]
    if media_type.strip().lower() != "application/json":
        raise ZendeskError(f"{context}: expected JSON Content-Type")
    try:
        data = response.json()
    except (ValueError, RecursionError):
        raise ZendeskError(f"{context}: invalid JSON") from None
    if not isinstance(data, dict):
        raise ZendeskError(f"{context}: expected a JSON object")
    return data


def _require_minimum(count: int) -> None:
    if count < _MIN_ARTICLES:
        raise ZendeskError(
            f"Expected at least {_MIN_ARTICLES} unique valid articles, got {count}"
        )


class ZendeskLoader:
    """Fetch public OptiSigns articles for one Zendesk Help Center locale."""

    def __init__(
        self,
        locale: str,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*", locale):
            raise ValueError("Invalid Zendesk locale")
        self._locale = locale.lower()
        self._endpoint = f"{_ORIGIN}/api/v2/help_center/{self._locale}/articles"
        self._client = client
        self._sleep = sleep
        self._invalid: list[InvalidArticle] = []
        self._unresolved: frozenset[int] = frozenset()

    @property
    def invalid_articles(self) -> tuple[InvalidArticle, ...]:
        """All rejected list rows, including duplicates and recovered articles."""
        return tuple(self._invalid)

    @property
    def rows_without_id(self) -> tuple[InvalidArticle, ...]:
        """Rejected rows lacking a usable positive integer ID."""
        return tuple(issue for issue in self._invalid if issue.article_id is None)

    @property
    def unresolved_article_ids(self) -> frozenset[int]:
        """Unique rejected IDs still missing after pagination and YouTube recovery."""
        return self._unresolved

    def fetch_articles(self) -> list[Article]:
        """Return unique valid articles with their original HTML.

        Raise ZendeskError if pagination is incomplete, the required YouTube
        article is unavailable, or fewer than 30 valid articles remain.
        """
        self._invalid.clear()
        self._unresolved = frozenset()
        self._remaining_wait: float = _RETRY_BUDGET
        session = nullcontext(self._client) if self._client is not None else httpx.Client()
        with session as client:
            articles = self._collect(client)
            if _YOUTUBE_ID not in articles:
                articles[_YOUTUBE_ID] = self._fetch_youtube(client)
        self._unresolved = frozenset(
            issue.article_id for issue in self._invalid
            if issue.article_id is not None and issue.article_id not in articles
        )
        _require_minimum(len(articles))
        return list(articles.values())

    def _collect(self, client: httpx.Client) -> dict[int, Article]:
        articles: dict[int, Article] = {}
        url = httpx.URL(f"{self._endpoint}.json", params={"page[size]": 35})
        seen_cursors: set[str] = set()
        while True:
            context = f"Zendesk page {len(seen_cursors) + 1}"
            page = self._get_json(client, url, context)
            rows = page.get("articles")
            if not isinstance(rows, list):
                raise ZendeskError(f"{context}: expected articles array")
            for row in rows:
                try:
                    article = _parse_article(row, self._locale)
                except ValueError as exc:
                    self._invalid.append(InvalidArticle(_article_id(row), str(exc)))
                    continue
                previous = articles.get(article.id)
                if previous is None or article.updated_at > previous.updated_at:
                    articles[article.id] = article

            meta = page.get("meta")
            if not isinstance(meta, dict) or type(meta.get("has_more")) is not bool:
                raise ZendeskError(f"{context}: invalid meta.has_more")
            if not meta["has_more"]:
                return articles
            url = self._next_url(page.get("links"), seen_cursors, context)

    def _next_url(self, links: object, seen: set[str], context: str) -> httpx.URL:
        link = links.get("next") if isinstance(links, dict) else None
        if not isinstance(link, str) or not link:
            raise ZendeskError(f"{context}: missing links.next")
        allowed = (self._endpoint, self._endpoint + ".json")
        if link.partition("?")[0] not in allowed or "#" in link:
            raise ZendeskError(f"{context}: unsafe links.next")
        try:
            url = httpx.URL(link)
            cursors = url.params.get_list("page[after]")
        except (httpx.InvalidURL, ValueError):
            raise ZendeskError(f"{context}: malformed links.next") from None
        if len(cursors) != 1 or not cursors[0].strip():
            raise ZendeskError(f"{context}: invalid next cursor")
        if cursors[0] in seen:
            raise ZendeskError(f"{context}: pagination loop")
        seen.add(cursors[0])
        return url

    def _fetch_youtube(self, client: httpx.Client) -> Article:
        context = f"Required YouTube article {_YOUTUBE_ID}"
        url = httpx.URL(f"{self._endpoint}/{_YOUTUBE_ID}.json")
        data = self._get_json(client, url, context)
        try:
            article = _parse_article(data.get("article"), self._locale)
        except ValueError as exc:
            raise ZendeskError(f"{context}: {exc}") from None
        if article.id != _YOUTUBE_ID:
            raise ZendeskError(f"{context}: unexpected id")
        return article

    def _get_json(self, client: httpx.Client, url: httpx.URL, context: str) -> dict:
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            retry_after = None
            try:
                response = client.get(url, timeout=_TIMEOUT, follow_redirects=False)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                failure = type(exc).__name__
            except (httpx.RequestError, httpx.InvalidURL) as exc:
                raise ZendeskError(f"{context}: {type(exc).__name__}") from None
            else:
                status = response.status_code
                if status == 200:
                    return _decode(response, context)
                failure = f"HTTP {status}"
                if status != 429 and not 500 <= status < 600:
                    raise ZendeskError(f"{context}: {failure}")
                retry_after = response.headers.get("Retry-After")

            if attempt == _MAX_ATTEMPTS:
                break
            delay = _retry_delay(retry_after, attempt)
            if delay > self._remaining_wait:
                raise ZendeskError(f"{context}: {failure} exceeds retry wait budget")
            self._remaining_wait -= delay
            self._sleep(delay)
        raise ZendeskError(f"{context}: {failure} after {_MAX_ATTEMPTS} attempts")
