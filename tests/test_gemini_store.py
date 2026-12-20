import hashlib
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from google import genai
from google.genai import errors, types

from src.models import Document, IndexResult
from src.providers import gemini_store
from src.providers.base import VectorStore
from src.providers.gemini_store import (
    GeminiStoreError, GeminiVectorStore, UploadProgress, create_store, estimate_chunks,
)


KEY = "dummy-secret-key"
STORE = "fileSearchStores/test-123"
OTHER = "fileSearchStores/another"
NAME = f"{STORE}/documents/article-123"
OP = f"{STORE}/upload/operations/op-1"
URL = "https://support.optisigns.com/hc/en-us/articles/42-Screen"
PENDING = types.UploadToFileSearchStoreOperation(name=OP)
ACTIVE = types.Document(name=NAME, state="STATE_ACTIVE")
PROCESSING = types.Document(name=NAME, state="STATE_PENDING")


def completed(name=NAME, parent=STORE):
    return types.UploadToFileSearchStoreOperation(
        name=OP, done=True,
        response=types.UploadToFileSearchStoreResponse(parent=parent, document_name=name),
    )


def api_error(code, message="", retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return errors.APIError(
        code, {"error": {"message": f"{message} Authorization: {KEY}"}},
        httpx.Response(code, headers=headers),
    )


@pytest.fixture
def document(tmp_path):
    text = f"# Screen\n\nArticle URL: {URL}\n\nTiếng Việt & 日本語\n"
    path = tmp_path / "42.md"
    path.write_bytes(text.encode())
    return Document(42, text, path, URL, hashlib.sha256(text.encode()).hexdigest())


@pytest.fixture
def client():
    sdk = Mock(spec=genai.Client)
    stores = sdk.file_search_stores
    stores.get.return_value = types.FileSearchStore(name=STORE)
    stores.upload_to_file_search_store.return_value = completed()
    stores.documents.get.return_value = ACTIVE
    return sdk


@pytest.fixture
def delays():
    return []


@pytest.fixture
def progress():
    return []


@pytest.fixture
def store(client, delays, progress):
    return GeminiVectorStore(
        KEY, STORE, client=client, timeout=10, sleep=delays.append,
        monotonic=lambda: sum(delays), on_progress=progress.append,
    )


@pytest.mark.parametrize(("words", "expected"), [
    (0, 0), (1, 1), (50, 1), (399, 1), (400, 1), (401, 2),
    (749, 2), (750, 2), (751, 3), (1099, 3), (1100, 3), (1101, 4),
    (1340, 4), (1450, 4), (1451, 5), (350_050, 1000),
])
def test_estimate_chunks_at_window_boundaries(words, expected):
    assert estimate_chunks("word " * words) == expected


@pytest.mark.parametrize("separator", ["   ", "\n", "\t", " \t\r\n\u2003"])
def test_estimate_chunks_unicode_and_whitespace(separator):
    assert estimate_chunks(separator) == 0
    text = separator.join(["Tiếng", "日本語"] * 200)
    assert estimate_chunks(text) == 1
    assert estimate_chunks(text + separator + "Việt") == 2


def test_estimate_chunks_uses_entire_uploaded_markdown(store, client, document):
    text = document.markdown + "## Steps\n- ![screen](./a.png)\n```py\nprint(42)\n```\n"
    text += "word " * (751 - len(text.split()))
    data = text.encode()
    document.path.write_bytes(data)
    article = replace(document, markdown=text, content_hash=hashlib.sha256(data).hexdigest())

    result = store.upload_and_wait(article)
    assert result == IndexResult(NAME, chunks_estimated=3)
    assert estimate_chunks(text) == result.chunks_estimated
    upload = client.file_search_stores.upload_to_file_search_store
    upload.assert_called_once()
    assert upload.call_args.kwargs["file"].read() == article.path.read_bytes() == data


def test_estimate_and_upload_share_window_settings(monkeypatch, store, client, document):
    monkeypatch.setattr(gemini_store, "_MAX_TOKENS_PER_CHUNK", 5)
    monkeypatch.setattr(gemini_store, "_MAX_OVERLAP_TOKENS", 2)
    assert len(document.markdown.split()) == 9
    assert store.upload_and_wait(document) == IndexResult(NAME, chunks_estimated=3)
    config = client.file_search_stores.upload_to_file_search_store.call_args.kwargs["config"]
    window = config.chunking_config.white_space_config
    assert (window.max_tokens_per_chunk, window.max_overlap_tokens) == (5, 2)
    strategy = gemini_store.chunking_strategy()
    assert (strategy["max_tokens_per_chunk"], strategy["max_overlap_tokens"]) == (5, 2)


def test_estimate_chunks_rejects_zero_stride(monkeypatch):
    monkeypatch.setattr(gemini_store, "_MAX_OVERLAP_TOKENS", gemini_store._MAX_TOKENS_PER_CHUNK)
    with pytest.raises(ValueError, match="overlap"):
        estimate_chunks("word " * 401)


def test_import_and_construction_are_offline_and_independent():
    script = """
import os
import sys
from unittest.mock import patch

def guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'sqlite3.connect'):
        raise AssertionError(event)

for key in ("API_KEY", "FILE_SEARCH_STORE_NAME", "GOOGLE_API_KEY", "GEMINI_API_KEY",
            "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_GENAI_USE_VERTEXAI"):
    os.environ.pop(key, None)
sys.addaudithook(guard)
from google import genai
with patch.object(genai, 'Client') as constructor:
    from src.providers.gemini_store import GeminiVectorStore
    constructor.assert_not_called()
with GeminiVectorStore('dummy', 'fileSearchStores/test') as adapter:
    assert adapter.store_id == 'fileSearchStores/test'
assert 'src.ingestion.loader' not in sys.modules
assert 'src.config' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1], check=True,
    )


@pytest.mark.parametrize("name", [
    "", None, "display", "fileSearchStores/", "fileSearchStores/..", NAME,
    "fileSearchStores/A_B", "fileSearchStores/" + "x" * 41, STORE + "?key=x",
])
def test_invalid_store(name):
    with pytest.raises(ValueError, match="FILE_SEARCH_STORE_NAME"):
        GeminiVectorStore(KEY, name)


def test_adapter_checks_provider_id_after_basic_config_validation(monkeypatch, client):
    from src.config import load_config

    monkeypatch.setenv("API_KEY", KEY)
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", "fileSearchStores/A_B")
    monkeypatch.setenv("DATA_DIR", "./data")
    monkeypatch.setenv("SOURCE_LOCALE", "en-us")
    config = load_config()
    with pytest.raises(ValueError, match="FILE_SEARCH_STORE_NAME"):
        GeminiVectorStore(config.api_key, config.file_search_store_name, client=client)
    assert not client.mock_calls


@pytest.mark.parametrize("settings", [
    {"api_key": " "}, {"timeout": 0}, {"timeout": float("inf")},
    {"poll_interval": -1}, {"poll_interval": float("nan")},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        GeminiVectorStore(**({"api_key": KEY, "store_name": STORE} | settings))


def test_existing_store_and_external_ownership(store, client):
    assert not client.mock_calls
    with store:
        assert store.store_id == STORE
        store.verify_store()
    assert client.file_search_stores.get.call_args.kwargs["name"] == STORE
    client.file_search_stores.get.side_effect = api_error(403)
    with pytest.raises(GeminiStoreError, match="permission"):
        store.verify_store()
    client.file_search_stores.create.assert_not_called()
    client.close.assert_not_called()


def test_owned_client_reused_and_closed(monkeypatch, client):
    factory = Mock(return_value=client)
    monkeypatch.setattr(genai, "Client", factory)
    with GeminiVectorStore(KEY, STORE) as store:
        store.verify_store()
        store.verify_store()
    factory.assert_called_once()
    assert factory.call_args.kwargs["api_key"] == KEY
    assert factory.call_args.kwargs["http_options"].retry_options.attempts == 1
    client.close.assert_called_once()


@pytest.mark.parametrize("code", [200, 403, 503])
def test_explicit_bootstrap_with_real_sdk(monkeypatch, code):
    requests = []
    real_client = genai.Client

    def respond(request):
        requests.append(request)
        return httpx.Response(code, json={"name": STORE} if code == 200 else {"error": {}})

    def offline_client(**kwargs):
        kwargs["http_options"].httpx_client = httpx.Client(transport=httpx.MockTransport(respond))
        return real_client(**kwargs)

    monkeypatch.setattr(genai, "Client", offline_client)
    if code == 200:
        assert create_store(KEY, "Trial") == STORE
    else:
        with pytest.raises(GeminiStoreError, match="Create store"):
            create_store(KEY, "Trial")
    request, = requests
    assert (request.method, request.url.path) == ("POST", "/v1/fileSearchStores")
    assert json.loads(request.content)["displayName"] == "Trial"


def test_real_sdk_wire_format_without_network(document, delays, caplog):
    caplog.set_level("INFO", logger="httpx")
    requests = []
    responses = iter([
        httpx.Response(200, headers={
            "X-Goog-Upload-URL": "https://mock.invalid/session?token=private-session",
        }, json={}),
        httpx.Response(200, headers={"X-Goog-Upload-Status": "final"}, json={"name": OP}),
        httpx.Response(200, json={
            "name": OP, "done": True, "response": {"parent": STORE, "documentName": NAME},
        }),
        httpx.Response(200, json={"name": NAME, "state": "STATE_ACTIVE"}),
        httpx.Response(200, json={}),
    ])

    def respond(request):
        requests.append(request)
        return next(responses)

    transport = httpx.MockTransport(respond)
    options = types.HttpOptions(httpx_client=httpx.Client(transport=transport))
    with genai.Client(api_key=KEY, vertexai=False, http_options=options) as sdk:
        store: VectorStore = GeminiVectorStore(KEY, STORE, client=sdk, sleep=delays.append)
        assert store.upload_and_wait(document) == IndexResult(NAME, chunks_estimated=1)
        store.delete_document(NAME)
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", f"/upload/v1/{STORE}:uploadToFileSearchStore"),
        ("POST", "/session"), ("GET", f"/v1/{OP}"),
        ("GET", f"/v1/{NAME}"), ("DELETE", f"/v1/{NAME}"),
    ]
    assert "private-session" not in caplog.text and KEY not in caplog.text
    assert "DELETE" in caplog.text
    assert all(0 < r.extensions["timeout"]["read"] <= 30 for r in requests)
    assert requests[0].headers["X-Goog-Upload-Command"] == "start"
    assert requests[0].headers["X-Goog-Upload-Header-Content-Type"] == "text/markdown"
    body = json.loads(requests[0].content)
    assert (body["displayName"], body["mimeType"]) == ("42.md", "text/markdown")
    # google-genai 3.12.0 preserves snake_case inside the nested request objects.
    assert body["chunkingConfig"] == {
        "white_space_config": {"max_tokens_per_chunk": 400, "max_overlap_tokens": 50},
    }
    assert body["customMetadata"] == [
        {"key": "article_id", "string_value": "42"},
        {"key": "source_url", "string_value": URL},
        {"key": "content_hash", "string_value": document.content_hash},
    ]
    assert requests[1].content == document.path.read_bytes() == document.markdown.encode()
    assert requests[-1].url.params["force"].lower() == "true"
    assert delays == [2]


def test_finalize_503_without_status_retries_only_same_session(
    document, monkeypatch, caplog, progress,
):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(time, "sleep", Mock())
    session = "https://mock.invalid/session?token=private-session"
    requests = []

    def respond(request):
        requests.append(request)
        if request.headers.get("X-Goog-Upload-Command") == "start":
            return httpx.Response(200, headers={"X-Goog-Upload-URL": session}, json={})
        return httpx.Response(503, json={"error": {"code": 503, "message": KEY}})

    transport = httpx.MockTransport(respond)
    options = types.HttpOptions(httpx_client=httpx.Client(transport=transport))
    with genai.Client(api_key=KEY, vertexai=False, http_options=options) as sdk:
        store = GeminiVectorStore(KEY, STORE, client=sdk, on_progress=progress.append)
        with pytest.raises(GeminiStoreError) as caught:
            store.upload_and_wait(document)

    start, *attempts = requests
    assert start.headers["X-Goog-Upload-Command"] == "start"
    assert len(attempts) > 1
    for request in attempts:
        assert request.headers["X-Goog-Upload-Command"] == "upload, finalize"
        assert str(request.url) == session
        assert request.content == document.markdown.encode()
    error = caught.value
    assert error.upload_uncertain and error.status_code == 503
    assert error.progress == UploadProgress(STORE, 42, document.content_hash)
    assert progress == []
    output = str(error) + repr(error.__notes__) + caplog.text
    assert KEY not in output and "private-session" not in output
    assert "chunks_estimated" not in output


def test_lost_finalize_response_does_not_start_a_second_upload(document):
    commands = []

    def respond(request):
        commands.append(request.headers["X-Goog-Upload-Command"])
        if commands[-1] == "start":
            return httpx.Response(
                200, headers={"X-Goog-Upload-URL": "https://mock.invalid/session"}, json={},
            )
        raise httpx.ReadTimeout(KEY)

    transport = httpx.MockTransport(respond)
    options = types.HttpOptions(httpx_client=httpx.Client(transport=transport))
    with genai.Client(api_key=KEY, vertexai=False, http_options=options) as sdk:
        with pytest.raises(GeminiStoreError) as caught:
            GeminiVectorStore(KEY, STORE, client=sdk).upload_and_wait(document)
    assert caught.value.upload_uncertain
    assert commands == ["start", "upload, finalize"]


def test_failed_upload_restores_log_filters_and_preserves_other_threads(
    store, client, document, caplog,
):
    loggers = [logging.getLogger(n) for n in ("httpx", "httpcore.http11", "httpcore.http2")]
    original = [logger.filters.copy() for logger in loggers]
    for logger in loggers:
        caplog.set_level("DEBUG", logger=logger.name)

    def fail(**kwargs):
        with ThreadPoolExecutor(max_workers=1) as worker:
            for logger in loggers:
                logger.debug("https://mock.invalid/session?token=private-session %s", KEY)
                worker.submit(logger.debug, "other thread").result()
        raise httpx.ReadTimeout(KEY)

    client.file_search_stores.upload_to_file_search_store.side_effect = fail
    with pytest.raises(GeminiStoreError):
        store.upload_and_wait(document)
    assert [logger.filters for logger in loggers] == original
    assert "private-session" not in caplog.text and KEY not in caplog.text
    for logger in loggers:
        logger.debug("after failure")
        assert (logger.name, logging.DEBUG, "other thread") in caplog.record_tuples
        assert (logger.name, logging.DEBUG, "after failure") in caplog.record_tuples


@pytest.mark.parametrize("scenario", ["finalize_503", "poll_403", "missing_response"])
def test_uncertain_upload_with_real_sdk(document, delays, scenario):
    requests = []

    def respond(request):
        requests.append((request.method, request.url.path))
        if request.headers.get("X-Goog-Upload-Command") == "start":
            return httpx.Response(
                200, headers={"X-Goog-Upload-URL": "https://mock.invalid/session"}, json={},
            )
        if request.method == "GET":
            return httpx.Response(403, json={"error": {"code": 403}})
        status = {"X-Goog-Upload-Status": "final"}
        if scenario == "finalize_503":
            return httpx.Response(503, headers=status, json={"error": {"code": 503}})
        body = {"name": OP} if scenario == "poll_403" else {"done": True}
        return httpx.Response(200, headers=status, json=body)

    transport = httpx.MockTransport(respond)
    options = types.HttpOptions(httpx_client=httpx.Client(transport=transport))
    with genai.Client(api_key=KEY, vertexai=False, http_options=options) as sdk:
        store = GeminiVectorStore(KEY, STORE, client=sdk, sleep=delays.append)
        with pytest.raises(GeminiStoreError) as caught:
            store.upload_and_wait(document)
    error = caught.value
    assert error.upload_uncertain
    assert error.status_code == {"finalize_503": 503, "poll_403": 403}.get(scenario)
    op = OP if scenario == "poll_403" else None
    assert error.progress == UploadProgress(STORE, 42, document.content_hash, op)
    assert [method for method, _ in requests] == ["POST", "POST"] + (["GET"] if op else [])


def test_upload_preserves_bytes_metadata_and_contract(store, client, document, progress):
    original = replace(document)
    stores = client.file_search_stores
    stores.upload_to_file_search_store.return_value.metadata = {"progress": 100}
    result = store.upload_and_wait(document)
    assert document == original
    assert result == IndexResult(NAME, None, "unavailable", chunks_estimated=1)
    stores.create.assert_not_called()
    stores.upload_to_file_search_store.assert_called_once()
    kwargs = stores.upload_to_file_search_store.call_args.kwargs
    assert kwargs["file_search_store_name"] == STORE
    assert kwargs["file"].read() == document.path.read_bytes() == original.markdown.encode()
    config = kwargs["config"]
    assert (config.display_name, config.mime_type) == ("42.md", "text/markdown")
    window = config.chunking_config.white_space_config
    assert (window.max_tokens_per_chunk, window.max_overlap_tokens) == (400, 50)
    assert config.http_options.retry_options.attempts == 1
    assert {m.key: m.string_value for m in config.custom_metadata} == {
        "article_id": "42", "source_url": URL, "content_hash": document.content_hash,
    }
    client.operations.get.assert_not_called()
    assert stores.documents.get.call_args.kwargs["name"] == NAME
    assert progress == [
        UploadProgress(STORE, 42, document.content_hash, OP),
        UploadProgress(STORE, 42, document.content_hash, OP, NAME),
    ]


@pytest.mark.parametrize("change", [
    {"markdown": "changed"}, {"content_hash": "bad"}, {"source_url": "different"},
    {"article_id": False},
])
def test_mismatches_never_upload(store, document, client, change):
    with pytest.raises(ValueError):
        store.upload_and_wait(replace(document, **change))
    assert not client.mock_calls


def test_missing_or_invalid_file(store, document, client, tmp_path):
    with pytest.raises(FileNotFoundError):
        store.upload_and_wait(replace(document, path=tmp_path / "missing.md"))
    other = tmp_path / "42.txt"
    other.write_bytes(document.path.read_bytes())
    for path in (tmp_path, other):
        with pytest.raises(ValueError):
            store.upload_and_wait(replace(document, path=path))
    assert not client.mock_calls


@pytest.mark.parametrize(("failure", "reason", "uncertain"), [
    (api_error(400, "Unsupported MIME type"), "MIME", False),
    (api_error(415), "MIME", False),
    (api_error(401), "authentication", False),
    (api_error(403), "permission", False),
    (api_error(409), "HTTP 409", True),
    (api_error(429), "quota", True),
    (api_error(503), "HTTP 503", True),
    (httpx.ReadTimeout(KEY), "timeout", True),
    (ConnectionError(KEY), "network", True),
    (RuntimeError(KEY), "unexpected", True),
])
def test_submission_failure_never_replays_or_leaks(
    store, client, document, failure, reason, uncertain, caplog, capsys,
):
    upload = client.file_search_stores.upload_to_file_search_store
    upload.side_effect = failure
    with pytest.raises(GeminiStoreError, match=reason) as caught:
        store.upload_and_wait(document)
    error = caught.value
    assert error.upload_uncertain is uncertain
    assert error.progress == UploadProgress(STORE, 42, document.content_hash)
    assert error.__context__ is None
    output = repr(store) + repr(error) + str(error) + caplog.text + repr(capsys.readouterr())
    assert KEY not in output and "Authorization" not in output and document.markdown not in output
    upload.assert_called_once()
    client.operations.get.assert_not_called()


def test_poll_and_retry_reads_only(store, client, delays, document):
    stores = client.file_search_stores
    stores.upload_to_file_search_store.return_value = PENDING
    client.operations.get.side_effect = [api_error(429, retry_after="2"), PENDING, completed()]
    stores.documents.get.side_effect = [httpx.ConnectError(KEY), PROCESSING, ACTIVE]
    assert store.upload_and_wait(document) == IndexResult(NAME, chunks_estimated=1)
    assert delays == [2, 2, 2, 1, 2]
    assert client.operations.get.call_args.kwargs["operation"] is PENDING
    stores.upload_to_file_search_store.assert_called_once()


@pytest.mark.parametrize("op", [
    types.UploadToFileSearchStoreOperation(done=False, error={"message": KEY}),
    types.UploadToFileSearchStoreOperation(done=True, error={}),
    types.UploadToFileSearchStoreOperation(done=True, error={"code": 0}),
    types.UploadToFileSearchStoreOperation(done=True, error={"code": [], "message": KEY}),
    completed().model_copy(update={"error": {"message": KEY}}),
    types.UploadToFileSearchStoreOperation(done=True),
    types.UploadToFileSearchStoreOperation(done=False),
    completed(None), completed("relative"), completed(STORE),
    completed(f"{OTHER}/documents/x"), completed(parent=OTHER),
    PENDING.model_copy(update={"name": f"{OTHER}/upload/operations/abc"}),
    completed().model_copy(update={"response": {"bad": KEY}}),
])
def test_ambiguous_operation_never_guesses(store, client, document, op):
    stores = client.file_search_stores
    stores.upload_to_file_search_store.return_value = op
    with pytest.raises(GeminiStoreError) as caught:
        store.upload_and_wait(document)
    assert KEY not in str(caught.value)
    assert caught.value.upload_uncertain
    assert not stores.documents.mock_calls
    stores.upload_to_file_search_store.assert_called_once()


@pytest.mark.parametrize("remote", [
    types.Document(name=NAME + "-other", state="STATE_FAILED"),
    types.Document(name=NAME, state="STATE_UNSPECIFIED"),
    types.Document(name=NAME),
    ACTIVE.model_copy(update={"state": "FUTURE_STATE"}),
    ACTIVE.model_copy(update={"name": NAME + "-other"}),
    ACTIVE.model_copy(update={"name": f"{OTHER}/documents/article"}),
])
def test_only_verified_active_document_succeeds(store, client, document, remote):
    client.file_search_stores.documents.get.return_value = remote
    with pytest.raises(GeminiStoreError) as caught:
        store.upload_and_wait(document)
    assert caught.value.progress == UploadProgress(STORE, 42, document.content_hash, OP, NAME)
    assert caught.value.upload_uncertain
    client.file_search_stores.documents.delete.assert_not_called()


@pytest.mark.parametrize("code", [403, 404, 503])
def test_document_read_failure_requires_reconciliation(store, client, document, code):
    stores = client.file_search_stores
    stores.documents.get.side_effect = api_error(code)
    with pytest.raises(GeminiStoreError) as caught:
        store.upload_and_wait(document)
    assert caught.value.upload_uncertain
    assert caught.value.progress.remote_document_name == NAME
    stores.upload_to_file_search_store.assert_called_once()


def test_confirmed_document_failure_is_definitive(store, client, document):
    stores = client.file_search_stores
    stores.documents.get.return_value = types.Document(name=NAME, state="STATE_FAILED")
    with pytest.raises(GeminiStoreError, match="indexing failed") as caught:
        store.upload_and_wait(document)
    assert not caught.value.upload_uncertain
    assert caught.value.progress.remote_document_name == NAME
    stores.upload_to_file_search_store.assert_called_once()


@pytest.mark.parametrize("during_operation", [True, False])
def test_shared_deadline(store, client, document, delays, during_operation):
    stores = client.file_search_stores
    stores.upload_to_file_search_store.return_value = PENDING
    client.operations.get.return_value = PENDING if during_operation else completed()
    stores.documents.get.return_value = PROCESSING
    with pytest.raises(GeminiStoreError, match="timed out") as caught:
        store.upload_and_wait(document)
    assert delays == [2] * 4
    assert caught.value.upload_uncertain
    assert caught.value.progress.operation_name == OP
    assert caught.value.progress.remote_document_name == (None if during_operation else NAME)
    stores.upload_to_file_search_store.assert_called_once()


@pytest.mark.parametrize(("failure", "attempts"), [
    (api_error(503), 3), (api_error(403), 1), (api_error(429, retry_after="50"), 1),
])
def test_failed_reads_retain_operation(store, client, document, failure, attempts, progress):
    upload = client.file_search_stores.upload_to_file_search_store
    upload.return_value = PENDING
    client.operations.get.side_effect = failure
    with pytest.raises(GeminiStoreError) as caught:
        store.upload_and_wait(document)
    assert progress == [caught.value.progress]
    assert caught.value.upload_uncertain
    assert progress == [UploadProgress(STORE, 42, document.content_hash, OP)]
    assert client.operations.get.call_count == attempts
    upload.assert_called_once()


@pytest.mark.parametrize(("poll", "uncertain"), [
    (None, True),
    (completed().model_copy(update={"name": OP + "-changed"}), True),
    (types.UploadToFileSearchStoreOperation(name=OP, done=True, error={"message": KEY}), False),
])
def test_malformed_or_failed_poll(store, client, document, poll, uncertain):
    stores = client.file_search_stores
    stores.upload_to_file_search_store.return_value = PENDING
    client.operations.get.return_value = poll
    with pytest.raises(GeminiStoreError) as caught:
        store.upload_and_wait(document)
    assert caught.value.progress.operation_name == OP
    assert caught.value.upload_uncertain is uncertain
    assert KEY not in str(caught.value)
    assert not stores.documents.mock_calls


@pytest.mark.parametrize(("code", "message", "reason"), [
    (7, "", "permission"), (8, "", "quota"), (16, "", "authentication"),
    (3, "Unsupported MIME type", "MIME"), (13, "", "provider error"),
])
def test_operation_errors_are_sanitized(store, client, document, code, message, reason):
    upload = client.file_search_stores.upload_to_file_search_store
    upload.return_value = types.UploadToFileSearchStoreOperation(
        name=OP, done=True, error={"code": code, "message": message + KEY},
    )
    with pytest.raises(GeminiStoreError, match=reason) as caught:
        store.upload_and_wait(document)
    assert not caught.value.upload_uncertain
    assert KEY not in str(caught.value)
    upload.assert_called_once()


@pytest.mark.parametrize("stage", ["operation", "document"])
def test_failed_progress_callback_keeps_identifiers(client, document, stage):
    callback = Mock(side_effect=([None] if stage == "document" else []) + [RuntimeError(KEY)])
    store = GeminiVectorStore(KEY, STORE, client=client, on_progress=callback)
    with pytest.raises(GeminiStoreError, match=f"Record {stage}") as caught:
        store.upload_and_wait(document)
    assert caught.value.upload_uncertain
    assert caught.value.progress.remote_document_name == (NAME if stage == "document" else None)
    assert caught.value.progress.operation_name == OP
    assert KEY not in str(caught.value)
    client.file_search_stores.upload_to_file_search_store.assert_called_once()
    client.file_search_stores.documents.get.assert_not_called()


@pytest.mark.parametrize("name", [
    None, "", STORE, "files/123", "documents/doc", f"{OTHER}/documents/doc",
    f"{STORE}/documents/", NAME + "/extra", NAME + "/../doc", NAME + "?force=true",
    NAME + "%2Fextra", NAME + "-", NAME + "\n", NAME + "x" * 40,
])
def test_reject_unsafe_deletions(store, client, name):
    with pytest.raises(ValueError):
        store.delete_document(name)
    assert not client.mock_calls


@pytest.mark.parametrize("code", [200, 404, 403, 503])
def test_delete_only_requested_document_once(store, client, code):
    stores = client.file_search_stores
    delete = stores.documents.delete
    if code != 200:
        delete.side_effect = api_error(code)
    if code in (200, 404):
        assert store.delete_document(NAME) is None
    else:
        with pytest.raises(GeminiStoreError, match="Delete document"):
            store.delete_document(NAME)
    delete.assert_called_once()
    assert delete.call_args.kwargs["name"] == NAME
    assert delete.call_args.kwargs["config"].force is True
    stores.delete.assert_not_called()
