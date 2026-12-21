"""Executed by run.py with the offline HTTP transport and synthetic inventory."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import httpx
import psycopg

import main
from src.adopt_file import main as adopt_cli
from src.config import database_options
from src.ingestion.loader import ZendeskLoader
from src.ingestion.transformer import MarkdownTransformer
from src.providers.openai_store import OpenAIVectorStore
from src.storage.postgres import PostgresStateRepository

case = sys.argv[1]
url = os.environ["T12_TEST_URL"]
store = os.environ["VECTOR_STORE_ID"]
assert database_options(url)["host"] == "db"
data = Path("/data")
assert not list(data.iterdir()) and (os.getuid(), os.getgid()) == (10001, 10001)
if case != "F":
    os.environ["DATABASE_URL"] = url
if case != "G":
    os.environ["OPENAI_API_KEY"] = "offline-only"


def snapshot():
    with psycopg.connect(**database_options(url), autocommit=True) as conn:
        result = {}
        for table in ("active", "pending_cleanup", "upload_recovery", "sync_runs"):
            result[table] = conn.execute(
                f"SELECT * FROM {table} WHERE store_id=%s ORDER BY 2", (store,)
            ).fetchall()
        result["schema"] = conn.execute(
            "SELECT oid, relname, xmin FROM pg_class WHERE relnamespace='public'::regnamespace ORDER BY oid"
        ).fetchall()
        return result


before = snapshot()
version = {"B": "A", "retry": "E", "F": "E", "G": "E", "resume": "J",
           "recover": "lost", "H": "I"}.get(case, case)
rows = [{"id": n, "title": "Title", "body": "<p>Synthetic " + (version if n == 1 else "A") + "</p>",
         "html_url": f"https://support.optisigns.com/hc/en-us/articles/{n}",
         "updated_at": "2026-01-01T00:00:00Z"} for n in range(1, 31)]
transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
    "articles": rows, "meta": {"has_more": False},
}))
api.sid = store
if case == "D":
    api.status = "failed"
if case == "E":
    api.override = lambda req, path: (httpx2.Response(500) if req.method == "DELETE"
                                      and len(api.calls("DELETE")) == 2 else None)


def interrupt(repo, progress, **kwargs):
    original(repo, progress, **kwargs)
    if progress.stage == "uploaded":
        raise KeyboardInterrupt


original = PostgresStateRepository.record_progress
if case == "J":
    PostgresStateRepository.record_progress = interrupt
if case == "lost":
    handle = api.handle

    def drop_response(req):
        response = handle(req)
        if req.method == "POST" and req.url.path.endswith("/vector_stores/" + store + "/files"):
            raise httpx2.ReadTimeout("private")
        return response

    api.handle = drop_response

with httpx.Client(transport=transport) as client, patch(
    "main.ZendeskLoader", lambda locale: ZendeskLoader(locale, client=client)
), patch("src.providers.openai_store.openai.OpenAI", side_effect=api.client) as constructor:
    if case in ("I", "H"):
        article = ZendeskLoader("en-us", client=client).fetch_articles()[0]
        doc = MarkdownTransformer(data / "articles").transform(article)
        if case == "I":
            with OpenAIVectorStore("dummy", store, on_progress=lambda _: None) as target:
                target.upload_and_wait(doc)
            api.requests.clear()
    if case == "H":
        args = ["--article-id", "1", "--file-id", "file-d1", "--sha256", doc.content_hash]
        assert adopt_cli([*args, "--dry-run"]) == 0 and snapshot() == before
        assert adopt_cli(args) == 0
        once = snapshot()
        assert len(once["active"]) == 1
        code = adopt_cli(args)
        assert once == snapshot() and not api.calls("POST")
    else:
        try:
            code = main.main(["--dry-run"] if case == "G" else [])
        except KeyboardInterrupt:
            assert case == "J"
            code = 130

after = snapshot()
assert not (data / "sync.sqlite3").exists()
if case in ("F", "G"):
    constructor.assert_not_called()
    assert after == before and not (data / "last-run.json").exists()
    assert len(list(data.glob("articles/*.md"))) == (30 if case == "G" else 0)
elif case == "J":
    assert after["active"] == before["active"]
    assert after["upload_recovery"][0][6:8] == ("uploaded", "file-d34")
    assert not (data / "last-run.json").exists()
elif case != "H":
    report = json.loads((data / "last-run.json").read_bytes())
    assert len(after["sync_runs"]) == len(before["sync_runs"]) + 1
    assert any(row[-1] == report for row in after["sync_runs"])
    assert "offline-only" not in str(report) and "Synthetic" not in str(report)
    assert len(after["active"]) == (0 if case == "I" else 30)
    assert len(after["upload_recovery"]) == int(case == "lost")
    metrics = tuple(report[k] for k in ("added", "updated", "skipped", "failed",
                                        "files_uploaded", "files_indexed", "pending_cleanup"))
    expected = {"A": (30, 0, 0, 0, 30, 30, 0), "B": (0, 0, 30, 0, 0, 0, 0),
                "C": (0, 1, 29, 0, 1, 1, 0), "D": (0, 0, 29, 1, 1, 0, 1),
                "E": (0, 1, 0, 0, 1, 1, 1), "retry": (0, 0, 30, 0, 0, 0, 0),
                "I": (0, 0, 0, 0, 0, 0, 0), "lost": (0, 0, 0, 1, 1, 0, 0),
                "resume": (0, 1, 29, 0, 0, 1, 0), "recover": (0, 1, 29, 0, 0, 1, 0)}
    assert metrics == expected[case], metrics
    assert len(api.calls("POST", "/files")) == metrics[4]
    assert len(after["pending_cleanup"]) == metrics[6]
    if case in ("B", "D", "retry", "lost"):
        assert before["active"] == after["active"]
    if case in ("B", "retry"):
        assert report["chunks_embedded"] == report["chunks_estimated"] == 0
    if case == "recover":
        assert not api.calls("POST")
    if not code:
        assert {row[3] for row in after["active"]} == set(api.links)
    print(metrics)
print("VERIFIED", case)
print("INVENTORY", json.dumps([api.uploads, api.links]))
raise SystemExit(code)
