import hashlib
from dataclasses import replace
from unittest.mock import Mock

import httpx2
import pytest

from offline_api import OfflineAPI
from src.adopt_file import adopt
from src.indexing.chunking import chunking_strategy, remote_strategy
from src.indexing.detector import ChangeDetector
from src.models import Document
from src.providers.base import VectorStoreError, check_file_id
from src.providers.openai_store import OpenAIVectorStore
from src.storage.base import StateError
from src.storage.sqlite import SQLiteStateRepository


@pytest.fixture
def api():
    return OfflineAPI()


@pytest.fixture
def doc(tmp_path):
    url = "https://support.optisigns.com/hc/en-us/articles/42-Test"
    text = f"# Test\n\nArticle URL: {url}\n\nTiếng Việt <|endoftext|>\n"
    path = tmp_path / "42.md"
    path.write_bytes(text.encode())
    return Document(42, text, path, url, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def store(api):
    with api.client() as client:
        with OpenAIVectorStore("dummy", api.sid, on_progress=Mock(), client=client) as target:
            yield target
        assert not client.is_closed()


@pytest.fixture
def state(tmp_path):
    with SQLiteStateRepository(tmp_path / "state.db") as repo:
        yield repo


def test_wire_format(store, api, doc):
    assert store.verify_documents({}, set(), set()) == 123
    assert api.requests[0] == ("GET", "/vector_stores/vs_test")
    result = store.upload_and_wait(doc)
    assert result.chunks_estimated == 1 and result.chunks_embedded is None
    assert api.uploads["file-d1"][1] == doc.markdown
    assert api.uploads["file-d1"][0]["filename"] == "42.md"
    item = api.links["file-d1"]
    assert item["attributes"] == dict(article_id="42", source_url=doc.source_url,
                                      content_hash=doc.content_hash)
    assert item["chunking_strategy"] == remote_strategy() == {
        "type": "static", "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 100}}
    assert [c.args[0].stage for c in store._progress.call_args_list] == [
        "uploaded", "attaching", "attached"]
    assert api.calls("POST") == ["/files", api.root + "/files"]


@pytest.mark.parametrize("bad", ["file-", "notafile", "../file-other", "file-a/b", "file-1?"])
def test_unsafe_ids(bad):
    with pytest.raises(ValueError):
        check_file_id(bad)


@pytest.mark.parametrize("change", [dict(content_hash="bad"), dict(article_id=2),
                                    dict(markdown=""), dict(source_url="wrong")])
def test_invalid_input(store, doc, api, change):
    with pytest.raises(ValueError):
        store.upload_and_wait(replace(doc, **change))
    assert not api.requests


@pytest.mark.parametrize("change", [dict(id="vs_wrong"), dict(status="expired"),
                                    dict(expires_at=1), dict(status="unknown")])
def test_invalid_store(store, api, change):
    api.override = lambda *_: httpx2.Response(200, json={
        "id": api.sid, "status": "completed", "file_counts": {}, **change})
    with pytest.raises(VectorStoreError):
        store.verify_store()


@pytest.mark.parametrize("code", [400, 401, 403, 404, 415, 429, 500, 503])
def test_no_write_retry(store, doc, api, code):
    api.override = lambda *_: httpx2.Response(code, json={"error": {
        "message": "Authorization: private", "code": "insufficient_quota"}})
    with pytest.raises(VectorStoreError) as failure:
        store.upload_and_wait(doc)
    assert "private" not in str(failure.value)
    assert failure.value.global_failure == (code not in (400, 415))
    assert failure.value.upload_uncertain == (code >= 500)
    assert api.requests == [("POST", "/files")]


def test_read_retry(store, api, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    api.override = lambda *_: httpx2.Response(503) if len(api.requests) < 3 else None
    assert store.verify_store().id == api.sid
    assert len(api.requests) == 3


@pytest.mark.parametrize("status", ["failed", "cancelled", "unknown"])
def test_terminal(store, api, doc, status):
    api.status = status
    with pytest.raises(VectorStoreError) as error:
        store.upload_and_wait(doc)
    assert error.value.progress.remote_document_name == "file-d1"
    assert error.value.upload_uncertain == (status == "unknown")


def test_polling(store, api, doc, monkeypatch):
    api.status = "in_progress"
    monkeypatch.setattr("time.sleep", lambda _: api.links["file-d1"].update(status="completed"))
    store.upload_and_wait(doc)
    assert len(api.calls("GET")) == 2


def test_timeout(store, api, doc, monkeypatch):
    api.status = "in_progress"
    clock = Mock()
    clock.monotonic.side_effect = [0, 1, 181]
    monkeypatch.setattr("src.providers.openai_store.time", clock)
    with pytest.raises(VectorStoreError, match="timed out") as error:
        store.upload_and_wait(doc)
    assert error.value.upload_uncertain


@pytest.mark.parametrize("stage", ["uploaded", "attaching", "attached"])
def test_lost_response_or_progress_write(store, api, doc, stage):
    def fail(req, path):
        if (stage == "uploaded" and path == "/files" or
                stage == "attaching" and req.method == "POST" and path != "/files"):
            raise httpx2.ReadTimeout("sensitive")

    api.override = fail
    if stage == "attached":
        store._progress.side_effect = [None, None, RuntimeError("sensitive")]
    with pytest.raises(VectorStoreError) as error:
        store.upload_and_wait(doc)
    assert "sensitive" not in str(error.value) and error.value.upload_uncertain
    assert len(api.calls("POST", "/files")) == 1
    if stage == "uploaded":
        assert error.value.progress is None
        return
    api.override = None
    if stage == "attaching":
        api.links["file-d1"] = dict(id="file-d1", vector_store_id=api.sid, status="completed",
            attributes=dict(article_id="42", source_url=doc.source_url, content_hash=doc.content_hash),
            chunking_strategy=remote_strategy())
    store.upload_and_wait(doc, resume=error.value.progress)
    assert len(api.calls("POST")) == 2


def test_resume_before_attach(store, api, doc):
    store._progress.side_effect = [RuntimeError("private"), None, None]
    with pytest.raises(VectorStoreError) as error:
        store.upload_and_wait(doc)
    assert api.calls("POST") == ["/files"]
    store.upload_and_wait(doc, resume=error.value.progress)
    assert api.calls("POST") == ["/files", api.root + "/files"]


def test_detach(store, api, doc):
    store.upload_and_wait(doc)
    api.links["file-d1"]["vector_store_id"] = "vs_other"
    with pytest.raises(VectorStoreError):
        store.delete_document("file-d1")
    assert not api.calls("DELETE")
    api.links["file-d1"]["vector_store_id"] = api.sid
    store.delete_document("file-d1")
    store.delete_document("file-d1")
    assert api.calls("DELETE") == [api.root + "/files/file-d1"]
    assert api.uploads and not api.links


def test_inventory_pagination(store, api, doc):
    store.upload_and_wait(doc)
    store.upload_and_wait(doc)
    with pytest.raises(VectorStoreError):
        store.verify_documents({}, set(), set())

    def pages(req, path):
        if path.endswith("/files"):
            more = b"after=" not in req.url.query
            item = api.links["file-d1" if more else "file-d2"]
            return httpx2.Response(200, json=dict(object="list", data=[item],
                                                   last_id=item["id"], has_more=more))
    api.override = pages
    store.verify_documents({}, set(api.links), set())
    api.override = lambda req, path: httpx2.Response(200, json=dict(
        object="list", data=[], has_more=False)) if path.endswith("/files") else None
    with pytest.raises(VectorStoreError):
        store.verify_documents({}, set(api.links), set())


def existing(store, state, doc, dry=False):
    return adopt(store, state, file_id="file-d1", article_id=42, sha256=doc.content_hash,
                 locale="en-us", dry_run=dry)


def test_adoption(store, state, doc, api):
    store.upload_and_wait(doc)
    api.requests.clear()
    assert existing(store, state, doc, True) == "ready"
    assert not state.get(api.sid, 42)
    assert existing(store, state, doc) == "adopted"
    before = state.get(api.sid, 42)
    assert existing(store, state, doc) == "already adopted"
    assert before == state.get(api.sid, 42)
    detector = ChangeDetector(chunking_strategy())
    assert detector.detect(doc, before) == "skipped"
    assert detector.detect(replace(doc, content_hash="changed"), before) == "updated"
    assert not api.calls("POST") and not api.calls("DELETE")
    assert "/files/file-d1/content" not in api.calls("GET")
    state.activate(replace(before, content_hash="conflict"))
    with pytest.raises(StateError):
        existing(store, state, doc)


@pytest.mark.parametrize("field", ["status", "vector_store_id", "id", "chunking", "article_id",
                                   "source_url", "content_hash", "bytes", "filename", "parsed",
                                   "extra", "recovery"])
def test_adoption_guards(store, state, doc, api, field):
    store.upload_and_wait(doc)
    item = api.links["file-d1"]
    if field == "chunking":
        item["chunking_strategy"]["static"]["chunk_overlap_tokens"] = 400
    elif field in ("source_url", "content_hash", "article_id"):
        item["attributes"][field] = "wrong"
    elif field in ("bytes", "filename"):
        api.uploads["file-d1"][0][field] = 1
    elif field == "parsed":
        api.uploads["file-d1"][1] += "!"
    elif field == "extra":
        store.upload_and_wait(doc)
    elif field == "recovery":
        state.begin_upload(api.sid, doc, "signature")
    else:
        item[field] = "different"
    with pytest.raises((StateError, VectorStoreError)):
        existing(store, state, doc)
    assert not state.get(api.sid, 42)


def test_rejected_attachment_reuses_file(store, api, doc):
    api.override = lambda req, path: (
        httpx2.Response(429) if path == api.root + "/files" else None)
    with pytest.raises(VectorStoreError) as failure:
        store.upload_and_wait(doc)
    assert failure.value.global_failure and failure.value.upload_uncertain
    assert failure.value.progress.stage == "uploaded"
    api.override = None
    store.upload_and_wait(doc, resume=failure.value.progress)
    assert api.calls("POST", "/files") == ["/files"]


def test_inconsistent_missing_association_is_not_acknowledged(store, api, doc):
    store.upload_and_wait(doc)
    api.override = lambda req, path: httpx2.Response(404) if path.endswith("file-d1") else None
    with pytest.raises(VectorStoreError):
        store.delete_document("file-d1")
    assert not api.calls("DELETE")


def test_confirmed_index_recovery_does_not_double_count(store, state, doc, api):
    from types import SimpleNamespace
    from src.indexing.pipeline import SyncPipeline
    from datetime import UTC, datetime

    detector = ChangeDetector(chunking_strategy())
    state.begin_upload(api.sid, doc, detector.indexing_signature)
    store.upload_and_wait(doc)
    progress = store._progress.call_args.args[0]
    state.record_progress(progress, indexed_at=datetime.now(UTC))
    loader = SimpleNamespace(fetch_articles=lambda: [SimpleNamespace(id=42)],
                             unresolved_article_ids=set(), rows_without_id=(), invalid_articles=())
    transformer = SimpleNamespace(transform=lambda _: doc)
    api.requests.clear()
    result = SyncPipeline(loader, transformer, detector, state, store).run()
    assert not api.calls("POST") and result.added == 1
    assert result.files_uploaded == result.files_indexed == result.chunks_estimated == 0
    assert not state.unresolved_uploads(api.sid)
