import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from src.ingestion.loader import ZendeskError, ZendeskLoader
from src.models import Article


ORIGIN = "https://support.optisigns.com"
API = f"{ORIGIN}/api/v2/help_center/en-us/articles"
NEXT = f"{API}.json?page%5Bafter%5D=abc&page%5Bsize%5D=35"
YOUTUBE = 360051014713


def record(article_id=YOUTUBE, locale="en-us", **changes):
    return {
        "id": article_id,
        "title": "  Ví dụ 日本語  ",
        "body": ' \n<p>Tiếng Việt &amp; 日本語</p>\n<img src="https://example.org/a"> ',
        "locale": locale,
        "draft": False,
        "html_url": f"{ORIGIN}/hc/{locale}/articles/{article_id}-Example",
        "url": f"{API}/{article_id}.json",
        "updated_at": "2025-01-01T01:30:00.123+07:00",
        **changes,
    }


def collection(count=30):
    return [record(), *(record(i) for i in range(1, count))]


def page(rows, next_url=None):
    return httpx.Response(200, json={
        "articles": rows,
        "meta": {"has_more": next_url is not None},
        "links": {"next": next_url},
    })


@pytest.fixture
def offline():
    replies = []
    requests = []
    waits = []

    def respond(request):
        requests.append(request)
        assert request.method == "GET"
        assert all(request.extensions["timeout"].values())
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    with httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        loader = ZendeskLoader(locale="en-us", client=client, sleep=waits.append)
        yield loader, replies, requests, waits
        assert not client.is_closed
        assert not replies


def test_single_page_preserves_original_fields_and_includes_youtube(offline):
    loader, replies, requests, waits = offline
    rows = collection()
    replies.append(page(rows))
    articles = loader.fetch_articles()
    assert len(articles) == 30
    assert articles[0] == Article(
        id=YOUTUBE, title=rows[0]["title"], body_html=rows[0]["body"],
        source_url=rows[0]["html_url"],
        updated_at=datetime(2024, 12, 31, 18, 30, 0, 123000, tzinfo=UTC),
    )
    assert all(article.updated_at.tzinfo is UTC for article in articles)
    assert loader.invalid_articles == ()
    assert len(requests) == 1
    assert requests[0].url == httpx.URL(API + ".json", params={"page[size]": 35})
    assert not waits


def test_cursor_pagination_retries_same_link_and_keeps_newest_in_place(offline):
    loader, replies, requests, waits = offline
    fixture = Path(__file__).parent / "fixtures/zendesk/synthetic_pages.json"
    first, second = json.loads(fixture.read_text(encoding="utf-8"))
    first["articles"].extend([record(), *(record(i) for i in range(3, 31))])
    second["articles"].extend([
        record(31), record(1, updated_at="2025-01-02T01:00:00+01:00"),
        record(1), record(1, body="", updated_at="2026-01-01T00:00:00Z"),
    ])
    replies.extend([
        httpx.Response(200, json=first),
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(200, json=second),
    ])
    articles = loader.fetch_articles()
    assert [a.id for a in articles] == [1, YOUTUBE, *range(3, 32)]
    assert articles[0].title == "Second version"
    assert [issue.article_id for issue in loader.invalid_articles] == [2, 1]
    assert loader.unresolved_article_ids == {2}
    assert [str(r.url) for r in requests[1:]] == [first["links"]["next"]] * 2
    assert waits == [7]


def test_empty_final_page(offline):
    loader, replies, requests, _ = offline
    replies.extend([page(collection(), NEXT), page([])])
    assert len(loader.fetch_articles()) == 30
    assert len(requests) == 2


@pytest.mark.parametrize("body", [
    "<p>&nbsp;</p>", "<div><br></div>", "<!-- no article -->",
    "<style>p { color: red }</style><script>alert(1)</script>",
])
def test_empty_html_does_not_count_toward_minimum(offline, body):
    loader, replies, _, _ = offline
    replies.append(page([*collection(29), record(101, body=body)]))
    with pytest.raises(ZendeskError, match="got 29"):
        loader.fetch_articles()
    issue, = loader.invalid_articles
    assert issue.article_id == 101 and "body" in issue.reason
    assert loader.unresolved_article_ids == {101}


def test_unresolved_ids_exclude_recovered_duplicates_and_unidentified_rows(offline):
    loader, replies, _, _ = offline
    replies.extend([
        page([*collection(), record(101, body=""), record(102, title="")], NEXT),
        page([record(101), record(102, body=""), {}, record(0), record(True)]),
    ])
    articles = loader.fetch_articles()
    assert [article.id for article in articles].count(101) == 1
    assert [issue.article_id for issue in loader.invalid_articles] == [
        101, 102, 102, None, None, None,
    ]
    assert loader.unresolved_article_ids == frozenset({102})
    assert loader.rows_without_id == loader.invalid_articles[-3:]

    replies.append(page(collection()))
    loader.fetch_articles()
    assert not loader.invalid_articles
    assert not loader.unresolved_article_ids
    assert not loader.rows_without_id


@pytest.mark.parametrize(("field", "value"), [
    ("id", None), ("id", True), ("id", 0), ("id", -1), ("id", "32"),
    ("title", None), ("title", "   "), ("body", None), ("body", " \n"), ("body", ""),
    ("updated_at", None), ("updated_at", "invalid"), ("updated_at", "2025-01-01T12:00:00"),
    ("updated_at", "2025-01-01T12:00:00+00:75"), ("updated_at", "2025-01-01X12:00:00Z"),
    ("updated_at", "2025-02-30T12:00:00Z"),
    ("updated_at", "0001-01-01T00:00:00+01:00"),
    ("draft", True), ("draft", "false"), ("locale", "fr-ca"),
    ("html_url", None), ("html_url", "invalid"), ("html_url", f"{API}/32.json"),
    ("html_url", f"{ORIGIN}/hc/en-us/articles/321-Wrong"),
    ("html_url", f"{ORIGIN}/hc/fr/articles/32"),
    ("html_url", "https://other.example/hc/en-us/articles/32"),
])
def test_invalid_rows_are_diagnosed_separately_and_reset_per_run(offline, field, value):
    loader, replies, _, _ = offline
    row = record(32)
    if value is None:
        del row[field]
    else:
        row[field] = value
    replies.extend([page([row, *collection()]), page(collection())])
    assert len(loader.fetch_articles()) == 30
    issue, = loader.invalid_articles
    assert field in issue.reason
    if field != "id":
        assert issue.article_id == 32
    loader.fetch_articles()
    assert not loader.invalid_articles


@pytest.mark.parametrize("data", [
    [], {}, {"articles": {}}, {"articles": None}, {"articles": []},
    {"articles": [], "meta": []}, {"articles": [], "meta": {}},
    {"articles": [], "meta": {"has_more": "false"}},
    {"articles": [], "meta": {"has_more": 1}},
    {"articles": [], "meta": {"has_more": True}},
    {"articles": [], "meta": {"has_more": True}, "links": {}},
])
def test_invalid_response_structure(offline, data):
    loader, replies, _, _ = offline
    replies.append(httpx.Response(200, json=data))
    with pytest.raises(ZendeskError, match="page 1"):
        loader.fetch_articles()


@pytest.mark.parametrize("link", [
    "", 42, NEXT.replace("https:", "http:"), NEXT.replace(ORIGIN, "https://localhost"),
    NEXT.replace(ORIGIN, ORIGIN + ".example"), NEXT.replace(ORIGIN, ORIGIN + ":8443"),
    NEXT.replace(ORIGIN, ORIGIN + "@example.org"), NEXT.replace("en-us", "fr"),
    NEXT.replace("/articles", "/sections"), NEXT + "#fragment",
    API + "?page[size]=35", API + "?page[after]=", NEXT + "&page[after]=other",
])
def test_rejects_invalid_next_before_request(offline, link):
    loader, replies, requests, _ = offline
    replies.append(page(collection(), link))
    with pytest.raises(ZendeskError, match="page 1"):
        loader.fetch_articles()
    assert len(requests) == 1


@pytest.mark.parametrize("repeated", [NEXT, API + "?other=1&page[after]=abc"])
def test_repeated_url_or_cursor(offline, repeated):
    loader, replies, requests, _ = offline
    replies.extend([page(collection(), NEXT), page([record(32)], repeated)])
    with pytest.raises(ZendeskError, match="pagination loop"):
        loader.fetch_articles()
    assert len(requests) == 2


@pytest.mark.parametrize("failure", [
    httpx.ConnectTimeout("timeout"), httpx.ReadTimeout("timeout"),
    httpx.ConnectError("unavailable"), httpx.Response(500), httpx.Response(503),
])
def test_transient_failure_then_success(offline, failure):
    loader, replies, _, waits = offline
    replies.extend([failure, page(collection())])
    assert len(loader.fetch_articles()) == 30
    assert waits == [1]


def test_later_page_exhausts_retries_without_returning_partial_collection(offline):
    loader, replies, requests, waits = offline
    replies.append(page(collection(), NEXT))
    replies.extend(httpx.Response(502) for _ in range(3))
    with pytest.raises(ZendeskError, match="page 2.*502.*3 attempts"):
        loader.fetch_articles()
    assert len(requests) == 4
    assert waits == [1, 2]


def test_retry_after_budget_applies_across_pages(offline):
    loader, replies, _, waits = offline
    replies.extend([
        httpx.Response(429, headers={"Retry-After": "40"}), page(collection(), NEXT),
        httpx.Response(503, headers={"Retry-After": "21"}),
    ])
    with pytest.raises(ZendeskError, match="budget"):
        loader.fetch_articles()
    assert waits == [40]


@pytest.mark.parametrize("retry_after", ["61", "Thu, 31 Dec 2099 23:59:59 GMT"])
def test_never_retries_before_long_retry_after(offline, retry_after):
    loader, replies, requests, waits = offline
    replies.append(httpx.Response(429, headers={"Retry-After": retry_after}))
    with pytest.raises(ZendeskError, match="429.*budget"):
        loader.fetch_articles()
    assert len(requests) == 1 and not waits


def test_connection_failure_does_not_expose_request_details(offline):
    loader, replies, _, waits = offline
    replies.extend(httpx.ConnectError("secret") for _ in range(3))
    with pytest.raises(ZendeskError, match="ConnectError after 3 attempts") as error:
        loader.fetch_articles()
    assert "secret" not in str(error.value)
    assert waits == [1, 2]


@pytest.mark.parametrize("status", [301, 302, 307, 400, 401, 403, 404])
def test_no_redirect_or_retry_for_permanent_failures(offline, status):
    loader, replies, requests, waits = offline
    replies.append(httpx.Response(status, headers={"Location": "http://localhost/secret"}))
    with pytest.raises(ZendeskError, match=str(status)) as error:
        loader.fetch_articles()
    assert "secret" not in str(error.value)
    assert len(requests) == 1 and not waits


@pytest.mark.parametrize(("media_type", "body"), [
    ("text/html", "<html>Login</html>"), ("text/plain", "{}"),
    ("application/json", "{broken"), ("application/json", "<html>Login</html>"),
])
def test_rejects_unexpected_content_without_leaking_body(offline, media_type, body):
    loader, replies, _, _ = offline
    replies.append(httpx.Response(200, headers={"Content-Type": media_type}, text=body))
    with pytest.raises(ZendeskError, match="JSON") as error:
        loader.fetch_articles()
    assert body not in str(error.value)


@pytest.mark.parametrize("missing", [
    [], [record(body="")], [record(draft=True)], [record(body="<p>&nbsp;</p>")],
])
def test_youtube_recovery_precedes_minimum_validation(offline, missing):
    loader, replies, requests, _ = offline
    replies.extend([
        page(collection()[1:] + missing, NEXT), page([]),
        httpx.Response(200, json={"article": record()}),
    ])
    articles = loader.fetch_articles()
    assert [a.id for a in articles] == [*range(1, 30), YOUTUBE]
    assert str(requests[2].url) == f"{API}/{YOUTUBE}.json"
    assert len(loader.invalid_articles) == len(missing)
    assert not loader.unresolved_article_ids


@pytest.mark.parametrize("response", [
    httpx.Response(404), httpx.Response(200, json={}),
    httpx.Response(200, json={"article": record(42)}),
    httpx.Response(200, json={"article": record(body="")}),
    httpx.Response(200, json={"article": record(body="<div><br></div>")}),
    httpx.Response(200, json={"article": record(html_url=record(42)["html_url"])}),
    httpx.Response(200, json={"article": record(locale="fr-ca")}),
])
def test_required_article_failure_even_with_enough_other_articles(offline, response):
    loader, replies, _, _ = offline
    replies.extend([page(collection(31)[1:]), response])
    with pytest.raises(ZendeskError, match=f"Required YouTube article {YOUTUBE}"):
        loader.fetch_articles()


def test_invalid_and_duplicate_rows_do_not_inflate_minimum(offline):
    loader, replies, _, _ = offline
    replies.append(page([*collection(29), record(1), record(32, body=""), None]))
    with pytest.raises(ZendeskError, match="at least 30.*got 29"):
        loader.fetch_articles()
    assert [item.article_id for item in loader.invalid_articles] == [32, None]


def test_internal_client_closed_on_failure_and_locale_used_for_recovery(monkeypatch):
    calls = []

    def respond(request):
        calls.append(request.url.path)
        return page([]) if len(calls) == 1 else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", lambda: client)
    with pytest.raises(ZendeskError, match="404"):
        ZendeskLoader("fr-CA").fetch_articles()
    assert client.is_closed
    assert calls == [
        "/api/v2/help_center/fr-ca/articles.json",
        f"/api/v2/help_center/fr-ca/articles/{YOUTUBE}.json",
    ]


def test_import_and_construction_do_not_access_network():
    script = """
import sys
def forbid_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError(event)
sys.addaudithook(forbid_network)
from src.ingestion.loader import ZendeskLoader
ZendeskLoader(locale="en-us")
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
