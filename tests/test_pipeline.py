import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from src.indexing.detector import ChangeDetector
from src.indexing.pipeline import SyncPipeline
from src.ingestion.loader import InvalidArticle, ZendeskError
from src.ingestion.transformer import MarkdownTransformer
from src.models import Article, IndexResult
from src.providers import gemini_store
from src.providers.base import UploadProgress, VectorStoreError
from src.providers.gemini_store import GeminiStoreError, chunking_strategy
from src.storage.sqlite import SQLiteStateRepository


STORE = "fileSearchStores/test"


def article(i):
    return Article(i, f"Title {i}", "<p>Body</p>", f"https://example.org/{i}", datetime.now(UTC))


class Source:
    invalid_articles = rows_without_id = ()
    unresolved_article_ids = frozenset()

    def __init__(self):
        self.rows = [article(1), article(2)]

    def fetch_articles(self):
        return self.rows

    def edit(self):
        self.rows[0] = replace(self.rows[0], body_html="Changed")


class Store:
    store_id = STORE
    fail_delete = False
    failure = None
    actual = 4
    estimate = 3

    def __init__(self):
        self.calls = []
        self.serial = 0

    def upload_and_wait(self, doc):
        self.serial += 1
        name = f"{self.store_id}/documents/d{self.serial}"
        self.calls.append(("upload", doc.article_id))
        if self.failure and doc.article_id == 1:
            error = GeminiStoreError("Private response")
            error.upload_uncertain = self.failure.startswith("uncertain")
            if self.failure != "uncertain-no-id":
                remote = name if self.failure in ("failed-document", "uncertain-document") else None
                error.progress = UploadProgress(self.store_id, doc.article_id, doc.content_hash,
                                                "operations/id", remote)
            raise error
        self.calls.append(("active", name))
        method = "exact" if self.actual is not None else "unavailable"
        return IndexResult(name, self.actual, method, self.estimate)

    def delete_document(self, name):
        self.calls.append(("delete", name))
        if self.fail_delete:
            raise VectorStoreError("Private response")


@pytest.fixture
def batch(tmp_path):
    source, store = Source(), Store()

    def run():
        store.calls.clear()
        with SQLiteStateRepository(tmp_path / "sync.sqlite3") as state:
            return SyncPipeline(source, MarkdownTransformer(tmp_path / "articles"),
                                ChangeDetector(chunking_strategy()), state, store).run()

    return source, store, run


def test_incremental_and_timestamp_only(batch, tmp_path, monkeypatch):
    source, store, run = batch
    first = run()
    assert first.status == "success"
    assert first.fetched_unique == first.added == first.files_uploaded == first.files_indexed == 2
    assert (first.chunks_embedded, first.chunks_estimated, first.chunk_count_method) == (8, 6, "exact")
    for _ in range(2):
        same = run()
        assert same.skipped == 2 and same.status == "success" and not store.calls
        assert same.files_uploaded == same.files_indexed == 0
        assert (same.chunks_embedded, same.chunks_estimated, same.chunk_count_method) == (0, 0, "exact")
        source.rows[0] = replace(source.rows[0], updated_at=datetime.now(UTC) + timedelta(days=1))

    activate = SQLiteStateRepository.activate

    def check_commit(repo, record):
        activate(repo, record)
        with SQLiteStateRepository(tmp_path / "sync.sqlite3", read_only=True) as reader:
            assert reader.get(STORE, 1) == record
            assert reader.pending_cleanup(STORE) == [STORE + "/documents/d1"]
        store.calls.append(("commit", record.remote_document_name))

    source.edit()
    with monkeypatch.context() as patch:
        patch.setattr(SQLiteStateRepository, "activate", check_commit)
        delta = run()
    assert (delta.updated, delta.skipped, delta.files_indexed) == (1, 1, 1)
    assert (delta.chunks_embedded, delta.chunks_estimated) == (4, 3)
    new = STORE + "/documents/d3"
    assert store.calls == [("upload", 1), ("active", new), ("commit", new),
                           ("delete", STORE + "/documents/d1")]
    source.rows.append(article(3))
    extra = run()
    assert (extra.added, extra.skipped, extra.files_uploaded) == (1, 2, 1)
    source.rows.pop()
    assert run().skipped == 2 and not store.calls


def test_configuration_change(batch, monkeypatch):
    source, store, run = batch
    run()
    monkeypatch.setattr(gemini_store, "_MAX_OVERLAP_TOKENS", 1)
    changed = run()
    assert changed.updated == changed.files_uploaded == 2
    assert run().skipped == 2 and not store.calls


def test_transform_failure_continues_independent_articles(batch):
    source, store, run = batch
    run()
    original = source.rows[0]
    source.rows[0] = replace(original, body_html="<nav>Noise</nav>")
    source.rows.append(article(3))
    result = run()
    assert (result.failed, result.added, result.skipped) == (1, 1, 1)
    source.rows[0] = original
    assert run().skipped == 3 and not store.calls


@pytest.mark.parametrize("failure, uploaded", [("failed-operation", 0), ("failed-document", 1)])
def test_definitive_failure_keeps_previous_and_retries(batch, tmp_path, failure, uploaded):
    source, store, run = batch
    run()
    source.edit()
    store.failure = failure
    failed = run()
    assert failed.failed == 1 and failed.files_uploaded == uploaded and failed.updated == 0
    assert failed.chunks_embedded == failed.chunks_estimated == failed.files_indexed == 0
    assert store.calls == [("upload", 1)]
    with SQLiteStateRepository(tmp_path / "sync.sqlite3") as state:
        assert state.get(STORE, 1).remote_document_name == STORE + "/documents/d1"
        assert not state.unresolved_uploads(STORE)
    store.failure = None
    retry = run()
    assert retry.updated == retry.files_uploaded == 1 and retry.status == "success"
    assert store.calls[-1] == ("delete", STORE + "/documents/d1")


def test_cleanup_retry_after_restart_without_reupload_and_isolated_stores(batch, tmp_path):
    source, store, run = batch
    run()
    source.edit()
    store.fail_delete = True
    result = run()
    assert result.status == "incomplete" and result.updated == result.pending_cleanup == 1
    assert result.failed == 0
    with SQLiteStateRepository(tmp_path / "sync.sqlite3") as state:
        assert state.get(STORE, 1).remote_document_name == STORE + "/documents/d3"
        assert state.pending_cleanup(STORE) == [STORE + "/documents/d1"]
    store.store_id = "fileSearchStores/other"
    assert run().added == 2 and all(action != "delete" for action, _ in store.calls)
    store.store_id = STORE
    store.fail_delete = False
    retry = run()
    assert (retry.status, retry.skipped, retry.pending_cleanup) == ("success", 2, 0)
    assert store.calls == [("delete", STORE + "/documents/d1")]


@pytest.mark.parametrize("failure", ["uncertain-no-id", "uncertain-operation", "uncertain-document"])
def test_uncertain_upload_is_never_replayed(batch, tmp_path, failure):
    source, store, run = batch
    store.failure = failure
    result = run()
    assert result.added == result.files_indexed == result.failed == 1
    assert result.files_uploaded == (2 if failure == "uncertain-document" else 1)
    assert result.status == "incomplete" and result.chunks_embedded is None
    assert result.chunk_count_method == "unavailable" and result.chunks_estimated == 3
    with sqlite3.connect(tmp_path / "sync.sqlite3") as db:
        row = db.execute("SELECT operation_name, remote_document_name FROM upload_recovery").fetchone()
    db.close()
    assert row[0] == (None if failure == "uncertain-no-id" else "operations/id")
    assert row[1] == (STORE + "/documents/d1" if failure == "uncertain-document" else None)
    source.edit()
    store.failure = None
    retry = run()
    assert retry.failed == retry.skipped == 1 and not store.calls
    assert retry.chunks_embedded is retry.chunks_estimated is None
    source.rows.pop(0)
    assert run().status == "incomplete" and not store.calls


def test_activation_failure_preserves_remote_identity(batch, tmp_path):
    source, store, run = batch
    run()
    source.edit()
    path = tmp_path / "sync.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("""
            CREATE TRIGGER fail BEFORE INSERT ON pending_cleanup
            BEGIN SELECT RAISE(ABORT, 'rollback'); END
        """)
    result = run()
    assert result.failed == result.files_uploaded == result.files_indexed == 1
    assert not result.updated and not result.pending_cleanup
    assert (result.chunks_estimated, result.chunks_embedded) == (3, 4)
    assert store.calls == [("upload", 1), ("active", STORE + "/documents/d3")]
    assert db.execute("SELECT remote_document_name FROM active WHERE article_id=1").fetchone() == (
        STORE + "/documents/d1",)
    assert db.execute("SELECT remote_document_name FROM upload_recovery WHERE indexed_at IS NOT NULL"
                      ).fetchone() == (STORE + "/documents/d3",)
    db.close()
    assert run().failed == 1 and not store.calls


def test_invalid_rows_do_not_double_count(batch):
    source, store, run = batch
    source.rows.extend([article(1), article(2)])
    source.rows_without_id = (InvalidArticle(None, "missing"),)
    source.invalid_articles = source.rows_without_id + tuple(
        InvalidArticle(i, "body") for i in (1, 3, 3)
    )
    source.unresolved_article_ids = frozenset({3})
    result = run()
    assert result.source_complete and result.fetched_unique == 3
    assert result.failed == 1 and result.added == 2 and result.status == "incomplete"
    assert "without an ID" in str(result.errors)


def test_partial_source_prevents_pending_deletes(batch, monkeypatch):
    source, store, run = batch
    run()
    source.edit()
    store.fail_delete = True
    run()

    def incomplete():
        raise ZendeskError("private URL")

    monkeypatch.setattr(source, "fetch_articles", incomplete)
    result = run()
    assert result.status == "incomplete" and not result.source_complete
    assert not result.failed and not store.calls and result.pending_cleanup == 1
    assert "private" not in str(result.errors)


@pytest.mark.parametrize("missing", ["actual", "estimate"])
def test_partial_measurement(batch, missing, monkeypatch):
    source, store, run = batch
    original = store.upload_and_wait

    def upload(doc):
        if doc.article_id == 1:
            setattr(store, missing, None)
        else:
            store.actual, store.estimate = 4, 3
        return original(doc)

    monkeypatch.setattr(store, "upload_and_wait", upload)
    result = run()
    assert result.status == "success"
    if missing == "actual":
        assert result.chunks_embedded is None and result.chunks_estimated == 6
        assert result.chunk_count_method == "unavailable" and result.warnings
    else:
        assert result.chunks_embedded == 8 and result.chunks_estimated is None
        assert result.chunk_count_method == "exact"


def test_interruption_before_progress_does_not_replay(batch, tmp_path, monkeypatch):
    source, store, run = batch

    def interrupt(doc):
        # A separate writer can acquire the lock while the remote call is in flight.
        with sqlite3.connect(tmp_path / "sync.sqlite3", timeout=0) as db:
            db.execute("BEGIN IMMEDIATE")
            assert db.execute("SELECT article_id FROM upload_recovery").fetchall() == [(1,)]
        db.close()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(store, "upload_and_wait", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run()
    retry = run()
    assert retry.failed == retry.added == 1
    assert ("upload", 1) not in store.calls and ("upload", 2) in store.calls


def test_wrong_store_result_is_not_activated_or_deleted(batch, monkeypatch):
    source, store, run = batch
    run()
    source.edit()
    with monkeypatch.context() as patch:
        patch.setattr(store, "upload_and_wait", lambda doc: IndexResult("files/shared"))
        result = run()
    assert result.failed == 1 and not result.updated and not result.files_indexed
    assert not store.calls
    assert run().failed == 1 and not store.calls


def test_unsafe_cleanup_entries_survive_without_deleting_any_document(batch, tmp_path):
    source, store, run = batch
    run()
    with sqlite3.connect(tmp_path / "sync.sqlite3") as db:
        db.executemany("INSERT INTO pending_cleanup VALUES (?, ?)", [
            (STORE, STORE + "/documents/d1"), (STORE, "fileSearchStores/other/documents/old"),
            (STORE, "files/shared"),
        ])
    db.close()
    result = run()
    assert result.status == "incomplete" and result.pending_cleanup == 3
    assert result.failed == 0 and result.skipped == 2 and not store.calls
