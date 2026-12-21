"""One invocation per fresh container. The fake SDK has a known independent inventory."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import httpx
import psycopg
from google.genai import types

import main
from src.config import database_options
from src.ingestion.loader import ZendeskLoader

case = sys.argv[1]
url = os.environ["T12_TEST_URL"]
store = os.environ["FILE_SEARCH_STORE_NAME"]
assert database_options(url)["host"] == "db"
data = Path("/data")
assert not list(data.iterdir()) and (os.getuid(), os.getgid()) == (10001, 10001)
if case != "F":
    os.environ["DATABASE_URL"] = url
if case != "G":
    os.environ["API_KEY"] = "offline-only"


def name(version, number=1):
    return f"{store}/documents/{version.lower()}-{number}"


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
remote = set()
if case != "A":
    remote = {name("A", n) for n in range(2, 31)}
    remote.add(name("A" if case in ("B", "C") else "C" if case in ("D", "E") else "E"))
if case == "E":
    remote.add(name("D"))
if case == "retry":
    remote.add(name("C"))

version = "A" if case in ("A", "B") else "C" if case == "C" else "E"
rows = [{"id": n, "title": "Title", "body": "<p>Synthetic " + (version if n == 1 else "A") + "</p>",
         "html_url": f"https://support.optisigns.com/hc/en-us/articles/{n}",
         "updated_at": "2026-01-01T00:00:00Z"} for n in range(1, 31)]
transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
    "articles": rows, "meta": {"has_more": False},
}))
sdk = Mock()
stores = sdk.file_search_stores
stores.get.return_value = types.FileSearchStore(name=store)
stores.documents.list.return_value = [types.Document(name=n, state="STATE_ACTIVE") for n in remote]


def upload(config, **kwargs):
    n = int(config.display_name.split(".")[0])
    return types.UploadToFileSearchStoreOperation(
        name=f"operations/op{n}", done=True,
        response=types.UploadToFileSearchStoreResponse(parent=store, document_name=name(case, n)),
    )


stores.upload_to_file_search_store.side_effect = upload
stores.documents.get.side_effect = lambda name, **kw: types.Document(
    name=name, state="STATE_FAILED" if case == "D" else "STATE_ACTIVE",
)
if case == "E":
    stores.documents.delete.side_effect = [None, RuntimeError("offline-only")]

with httpx.Client(transport=transport) as client, patch(
    "main.ZendeskLoader", lambda locale: ZendeskLoader(locale, client=client)
), patch("src.providers.gemini_store.genai.Client", return_value=sdk) as constructor:
    code = main.main(["--dry-run"] if case == "G" else [])

after = snapshot()
assert not (data / "sync.sqlite3").exists()
if case in ("F", "G"):
    constructor.assert_not_called()
    assert after == before and not (data / "last-run.json").exists()
    assert len(list(data.glob("articles/*.md"))) == (30 if case == "G" else 0)
    print("VERIFIED", case, "no Gemini, unchanged schema/state/history")
else:
    report = json.loads((data / "last-run.json").read_bytes())
    assert len(after["sync_runs"]) == len(before["sync_runs"]) + 1
    assert any(row[-1] == report for row in after["sync_runs"])
    assert "offline-only" not in str(report) and "Synthetic" not in str(report)
    assert len(after["active"]) == 30 and not after["upload_recovery"]
    metrics = tuple(report[k] for k in ("added", "updated", "skipped", "failed",
                                        "files_uploaded", "files_indexed", "pending_cleanup"))
    expected = {"A": (30, 0, 0, 0, 30, 30, 0), "B": (0, 0, 30, 0, 0, 0, 0),
                "C": (0, 1, 29, 0, 1, 1, 0), "D": (0, 0, 29, 1, 1, 0, 1),
                "E": (0, 1, 29, 0, 1, 1, 1), "retry": (0, 0, 30, 0, 0, 0, 0)}
    assert metrics == expected[case], metrics
    assert stores.upload_to_file_search_store.call_count == metrics[4]
    assert len(after["pending_cleanup"]) == metrics[6]
    assert after["active"][0][3] == name("C" if case == "D" else version)
    if case in ("B", "D", "retry"):
        assert before["active"] == after["active"]
    if case in ("B", "retry"):
        assert report["chunks_embedded"] == report["chunks_estimated"] == 0
    deletes = [c.kwargs["name"] for c in stores.documents.delete.call_args_list]
    assert deletes == {"C": [name("A")], "E": [name("D"), name("C")],
                       "retry": [name("C")]}.get(case, []), deletes
    print("VERIFIED", case, metrics)
raise SystemExit(code)
