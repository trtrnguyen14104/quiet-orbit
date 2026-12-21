import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest
import httpx2
from offline_api import OfflineAPI

import main
from src.ingestion.loader import ZendeskLoader
from src.indexing.chunking import chunking_strategy


STORE = "vs_test"
SECRET = "private-token-never-log"
PRIVATE = "Authorization: Bearer " + SECRET + " https://private.example/session"
FIRST = "file-d1"


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("VECTOR_STORE_ID", STORE)
    monkeypatch.setenv("SOURCE_LOCALE", "en-us")
    rows = [{
        "id": i, "title": "Title", "body": "<p>Private article text</p>",
        "html_url": f"https://support.optisigns.com/hc/en-us/articles/{i}",
        "updated_at": "2026-01-01T00:00:00Z",
    } for i in range(1, 31)]
    page = {"articles": rows, "meta": {"has_more": False}}
    stores = OfflineAPI()
    constructor = Mock(side_effect=stores.client)
    monkeypatch.setattr("src.providers.openai_store.openai.OpenAI", constructor)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=page))
    with httpx.Client(transport=transport) as client:
        monkeypatch.setattr(main, "ZendeskLoader", lambda locale: ZendeskLoader(locale, client=client))
        yield page, constructor, stores


def report(path):
    return json.loads((path / "last-run.json").read_text(encoding="utf-8"))


def test_real_entry_point_with_offline_clients(job, tmp_path, capsys):
    page, constructor, stores = job
    assert main.main([]) == 0
    data = report(tmp_path)
    assert UUID(data["run_id"])
    start, end = (datetime.fromisoformat(data[key]) for key in ("started_at", "finished_at"))
    assert end >= start and start.utcoffset() == end.utcoffset() == timedelta(0)
    assert data["duration_seconds"] >= 0
    assert data["status"] == "success" and data["source_complete"]
    assert data["fetched_unique"] == data["added"] == data["files_uploaded"] == 30
    assert data["files_indexed"] == data["chunks_estimated"] == 30
    assert data["chunks_embedded"] is None and data["chunk_count_method"] == "unavailable"
    assert data["chunking_strategy"] == chunking_strategy()
    assert not data["errors"] and data["warnings"]
    assert "Exact embedded chunk count unavailable" in capsys.readouterr().out
    assert stores.clients[0].is_closed()
    assert main.main([]) == 0
    same = report(tmp_path)
    assert same["run_id"] != data["run_id"]
    assert same["skipped"] == 30 and same["files_uploaded"] == same["files_indexed"] == 0
    assert same["chunks_embedded"] == same["chunks_estimated"] == 0
    assert same["chunk_count_method"] == "exact" and not same["warnings"]
    assert len(stores.calls("POST", "/files")) == 30
    assert not stores.calls("DELETE")

    rows = page["articles"]
    for row in rows[:3]:
        row["body"] = "<p>" + "changed " * 801 + "</p>"
    rows[3]["updated_at"] = "2026-02-01T00:00:00Z"
    for i in (31, 32):
        rows.append(dict(rows[3], id=i, html_url=f"https://support.optisigns.com/hc/en-us/articles/{i}"))
    stores.requests.clear()
    assert main.main([]) == 0
    delta = report(tmp_path)
    assert (delta["added"], delta["updated"], delta["skipped"], delta["failed"]) == (2, 3, 27, 0)
    assert delta["files_uploaded"] == delta["files_indexed"] == 5
    assert delta["chunks_estimated"] == 8 and delta["chunks_embedded"] is None
    assert [u[0]["filename"] for u in list(stores.uploads.values())[-5:]] == [
        "1.md", "2.md", "3.md", "31.md", "32.md",
    ]
    assert stores.calls("DELETE") == [stores.root + f"/files/file-d{i}" for i in (1, 2, 3)]


@pytest.mark.parametrize("variable", ["OPENAI_API_KEY", "VECTOR_STORE_ID"])
def test_missing_configuration(job, monkeypatch, variable):
    monkeypatch.delenv(variable)
    assert main.main([]) != 0
    job[1].assert_not_called()


@pytest.mark.parametrize("case", ["pagination", "minimum", "invalid", "empty", "no-id"])
def test_source_and_article_errors(job, tmp_path, case):
    page, _, stores = job
    if case == "pagination":
        page["meta"]["has_more"] = True
    elif case == "minimum":
        page["articles"].pop()
    elif case == "invalid":
        page["articles"].append({"id": 31})
    elif case == "empty":
        page["articles"][0]["body"] = "<nav>Noise</nav>"
    else:
        page["articles"].append({})
    assert main.main([]) != 0
    data = report(tmp_path)
    assert data["status"] == "incomplete"
    if case in ("pagination", "minimum"):
        assert not data["source_complete"] and not data["failed"]
        assert not stores.calls("POST")
    else:
        assert data["source_complete"] and data["failed"] == (0 if case == "no-id" else 1)
        assert data["fetched_unique"] == data["added"] + data["failed"]


def test_oversized_source_id_does_not_interrupt_sync(job, tmp_path):
    rows = job[0]["articles"]
    invalid_id = 2**63
    rows.insert(0, dict(rows[0], id=invalid_id,
                        html_url=f"https://support.optisigns.com/hc/en-us/articles/{invalid_id}"))
    assert main.main([]) != 0
    data = report(tmp_path)
    assert data["source_complete"] and data["added"] == data["files_indexed"] == 30
    assert "without an ID" in str(data["errors"])
    assert not (tmp_path / "articles" / f"{invalid_id}.md").exists()


def test_resolved_invalid_duplicate_is_only_a_warning(job, tmp_path):
    job[0]["articles"].insert(0, {"id": 1})
    assert main.main([]) == 0
    data = report(tmp_path)
    assert data["fetched_unique"] == data["added"] == 30
    assert data["failed"] == 0 and "Rejected source rows" in str(data["warnings"])


def test_below_minimum_preserves_unresolved_article_diagnostics(job, tmp_path):
    job[0]["articles"][0]["body"] = ""
    assert main.main([]) != 0
    data = report(tmp_path)
    assert data["fetched_unique"] == 30 and data["failed"] == 1
    assert not data["source_complete"] and not data["files_uploaded"]
    assert not job[2].calls("POST")


@pytest.mark.parametrize("stage", ["verify", "upload", "poll", "cleanup"])
def test_safe_errors_and_exit_codes(job, tmp_path, capsys, caplog, stage):
    page, _, stores = job
    if stage == "cleanup":
        assert main.main([]) == 0
        page["articles"][0]["body"] = "Changed"

    def deny(req, path):
        if {"verify": path == stores.root, "upload": path == "/files",
            "poll": path.endswith(FIRST), "cleanup": req.method == "DELETE"}[stage]:
            return httpx2.Response(403, json={"error": {"message": PRIVATE}})

    stores.override = deny

    assert main.main([]) != 0
    data = report(tmp_path)
    assert data["status"] == "incomplete" and data["errors"]
    if stage == "verify":
        assert not stores.calls("POST")
    elif stage == "cleanup":
        assert data["pending_cleanup"] == data["updated"] == 1 and not data["failed"]
    else:
        assert len(stores.calls("POST", "/files")) == 1
        assert data["files_uploaded"] == int(stage == "poll") and data["files_indexed"] == 0
        if stage == "poll":
            with sqlite3.connect(tmp_path / "sync.sqlite3") as db:
                assert db.execute("SELECT operation_name, remote_document_name FROM upload_recovery"
                                  ).fetchone() == ("attached", FIRST)
            db.close()
            page["articles"].pop(0)
            page["articles"].append(dict(page["articles"][0], id=31,
                                         html_url="https://support.optisigns.com/hc/en-us/articles/31"))
            stores.override = None
            assert main.main([]) != 0
            assert report(tmp_path)["failed"] == 0
    captured = capsys.readouterr()
    output = captured.out + captured.err + caplog.text + json.dumps(data)
    for forbidden in (SECRET, "Authorization", "private.example", "Private article text"):
        assert forbidden not in output


def test_report_failure_preserves_previous_and_removes_temp_file(job, tmp_path, monkeypatch, capsys):
    path = tmp_path / "last-run.json"
    path.write_bytes(b"previous")
    replace = Path.replace
    attempted = []

    def fail(self, target):
        if target == path:
            assert self.parent == tmp_path and self != path
            assert json.loads(self.read_bytes())["status"] == "success"
            attempted.append(self)
            raise OSError(PRIVATE)
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail)
    assert main.main([]) != 0
    output = capsys.readouterr().out
    assert "Run ID:" in output and "Files indexed: 30" in output
    assert path.read_bytes() == b"previous"
    assert len(attempted) == 1 and not attempted[0].exists()


def test_database_failure_exits_before_upload(job, tmp_path):
    (tmp_path / "sync.sqlite3").write_bytes(b"invalid database")
    assert main.main([]) != 0
    job[1].assert_not_called()


@pytest.mark.parametrize("with_store", [True, False])
def test_dry_run_without_state(job, monkeypatch, tmp_path, capsys, with_store):
    monkeypatch.delenv("OPENAI_API_KEY")
    if not with_store:
        monkeypatch.delenv("VECTOR_STORE_ID")
    assert main.main(["--dry-run"]) == 0
    job[1].assert_not_called()
    assert not (tmp_path / "sync.sqlite3").exists()
    assert not (tmp_path / "last-run.json").exists()
    assert len(list((tmp_path / "articles").glob("*.md"))) == 30
    out = capsys.readouterr().out
    assert "Comparison unavailable" in out and "Projected chunks (all transformed articles): 30" in out
    assert "Files uploaded" not in out


def test_dry_run_read_only_delta_with_pending_cleanup(job, monkeypatch, tmp_path, capsys):
    page, constructor, stores = job
    assert main.main([]) == 0
    page["articles"][0]["body"] = "Changed"
    stores.override = lambda req, _: httpx2.Response(403) if req.method == "DELETE" else None
    assert main.main([]) != 0
    assert "cleanup failed (HTTP 403)" in str(report(tmp_path)["errors"])
    capsys.readouterr()
    constructor.reset_mock()
    page["articles"][1]["body"] = "Changed"
    page["articles"].append(dict(page["articles"][0], id=31,
                                 html_url="https://support.optisigns.com/hc/en-us/articles/31"))
    monkeypatch.delenv("OPENAI_API_KEY")
    files = [tmp_path / "sync.sqlite3", tmp_path / "last-run.json"]
    before = [p.read_bytes() for p in files]
    # Prediction must not make a database round trip per article.
    monkeypatch.setattr(main.SQLiteStateRepository, "get", Mock(side_effect=AssertionError))
    assert main.main(["--dry-run"]) == 0
    constructor.assert_not_called()
    assert before == [p.read_bytes() for p in files]
    out = capsys.readouterr().out
    assert "Predicted Added: 1" in out and "Predicted Updated: 1" in out
    assert "Predicted Skipped: 29" in out and "Projected chunks (delta): 2" in out


def test_import_does_not_execute(tmp_path):
    script = """
import sys
def guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'sqlite3.connect'):
        raise AssertionError(event)
sys.addaudithook(guard)
sys.path.insert(0, sys.argv[1])
import main
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[1])],
        cwd=tmp_path, capture_output=True, check=True,
    )
    assert not result.stdout and not result.stderr and not list(tmp_path.iterdir())
