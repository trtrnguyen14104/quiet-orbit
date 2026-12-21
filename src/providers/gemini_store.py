import hashlib
import io
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Self, TypeGuard

import httpx
from google import genai
from google.genai import errors, types

from src.models import Document, IndexResult
from src.providers.base import UploadProgress, VectorStoreError


_ID = r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?"
_REQUEST_TIMEOUT = 30
_MAX_TOKENS_PER_CHUNK = 400
_MAX_OVERLAP_TOKENS = 50


def chunking_strategy() -> dict[str, str | int]:
    return {
        "type": "white_space",
        "max_tokens_per_chunk": _MAX_TOKENS_PER_CHUNK,
        "max_overlap_tokens": _MAX_OVERLAP_TOKENS,
        "estimation_method": "sliding_window",
    }


def estimate_chunks(text: str) -> int:
    """Assume maximum overlap. Word boundaries can vary by language and provider."""
    words = len(text.split())
    if words == 0:
        return 0
    if words <= _MAX_TOKENS_PER_CHUNK:
        return 1

    stride = _MAX_TOKENS_PER_CHUNK - _MAX_OVERLAP_TOKENS
    if stride <= 0:
        raise ValueError("Chunk size must exceed overlap")
    remaining = words - _MAX_TOKENS_PER_CHUNK
    return 1 + (remaining + stride - 1) // stride


class GeminiStoreError(VectorStoreError):
    """Sanitized failure. An uncertain upload requires remote reconciliation.

    A false flag does not authorize a retry. A failed document can still exist.
    """

    status_code: int | None = None
    transient = False
    retry_after: float | None = None


class _IndexingFailed(GeminiStoreError):
    """Gemini confirmed failure for this operation or its verified document."""


def _http_options(seconds: float = _REQUEST_TIMEOUT) -> types.HttpOptions:
    return types.HttpOptions(
        timeout=max(1, int(seconds * 1000)),
        retry_options=types.HttpRetryOptions(attempts=1),
    )


def _retry_after(response: object) -> float | None:
    value = getattr(response, "headers", {}).get("Retry-After")
    if not value:
        return None
    if re.fullmatch(r"[0-9]+", value):
        return float(value)
    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return None


@contextmanager
def _private_upload() -> Iterator[None]:
    """Resumable session URLs can appear in HTTPX INFO and HTTP Core DEBUG logs."""
    thread = threading.get_ident()

    def other_thread(record: logging.LogRecord) -> bool:
        return record.thread != thread

    loggers = [logging.getLogger(n) for n in ("httpx", "httpcore.http11", "httpcore.http2")]
    for logger in loggers:
        logger.addFilter(other_thread)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(other_thread)


def _call[T](action: str, request: Callable[..., T], **kwargs: object) -> T:
    """Keep exception text, URLs and response bodies out of diagnostics."""
    try:
        return request(**kwargs)
    except errors.APIError as exc:
        code = exc.code if type(exc.code) is int else 0
        reason = {
            401: "authentication failed",
            403: "permission denied",
            404: "resource not found",
            429: "quota or rate limit exceeded",
        }.get(code, "request failed")
        message = str(exc.message or "").lower()
        if code == 415 or (code == 400 and "mime" in message):
            reason = "unsupported MIME type"
        elif code == 400 and "api key" in message:
            reason = "authentication failed"
        failure = GeminiStoreError(f"{action}: {reason} (HTTP {code})")
        failure.status_code = code
        failure.global_failure = (
            code in (401, 403, 429) or reason == "authentication failed"
            or (code == 404 and action == "Submit upload")
        )
        failure.transient = code in (408, 429) or 500 <= code < 600
        failure.retry_after = _retry_after(exc.response)
    except (httpx.TransportError, TimeoutError, ConnectionError):
        failure = GeminiStoreError(f"{action}: network failure or timeout")
        failure.transient = True
    except Exception:
        failure = GeminiStoreError(f"{action}: unexpected failure")
    raise failure


def _client(api_key: str) -> genai.Client:
    if not api_key or not api_key.strip():
        raise ValueError("Missing API_KEY")
    return _call(
        "Initialize client", genai.Client,
        api_key=api_key.strip(), vertexai=False, http_options=_http_options(),
    )


def _valid_store(name: str | None) -> TypeGuard[str]:
    return isinstance(name, str) and bool(re.fullmatch(f"fileSearchStores/{_ID}", name))


def create_store(api_key: str, display_name: str) -> str:
    """Explicit one-time bootstrap. Persist the returned name outside this module."""
    if not display_name.strip():
        raise ValueError("Missing store display name")
    with _client(api_key) as client:
        store = _call(
            "Create store", client.file_search_stores.create,
            config=types.CreateFileSearchStoreConfig(display_name=display_name),
        )
        if not isinstance(store, types.FileSearchStore) or not _valid_store(store.name):
            raise GeminiStoreError("Create store: invalid resource name")
        return store.name


def _payload(document: Document) -> bytes:
    if type(document.article_id) is not int or document.article_id <= 0:
        raise ValueError("Invalid article ID")
    path = document.path
    if not isinstance(path, Path):
        raise ValueError("Invalid Markdown path")
    if not path.exists():
        raise FileNotFoundError("Missing Markdown file")
    if path.suffix.lower() != ".md" or not path.is_file():
        raise ValueError("Expected a Markdown file")
    data = path.read_bytes()
    if not isinstance(document.markdown, str) or not document.markdown.strip():
        raise ValueError("Expected nonempty Markdown")
    if data != document.markdown.encode("utf-8"):
        raise ValueError("Markdown content mismatch or empty file")
    if hashlib.sha256(data).hexdigest() != document.content_hash:
        raise ValueError("Markdown hash mismatch")
    citation = f"Article URL: {document.source_url}"
    if not document.source_url or citation not in document.markdown.splitlines():
        raise ValueError("Missing or mismatched Article URL")
    return data


class GeminiVectorStore:
    """Reuse one client. Close owned clients with close() or a with block.

    load_config checks the store path structure. This adapter enforces Gemini's
    resource ID rules before creating a client or sending any request.
    """

    def __init__(
        self,
        api_key: str,
        store_name: str,
        *,
        client: genai.Client | None = None,
        timeout: float = 300,
        poll_interval: float = 2,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        on_progress: Callable[[UploadProgress], None] | None = None,
    ) -> None:
        if not _valid_store(store_name):
            raise ValueError("Invalid FILE_SEARCH_STORE_NAME")
        if not all(math.isfinite(n) and n > 0 for n in (timeout, poll_interval)):
            raise ValueError("Expected positive finite timeout and poll interval")
        self._store_id = store_name
        self._owns_client = client is None
        self._client = _client(api_key) if client is None else client
        self._timeout = timeout
        self._interval = poll_interval
        self._sleep = sleep
        self._clock = monotonic
        self._on_progress = on_progress

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
            self._owns_client = False

    @property
    def store_id(self) -> str:
        return self._store_id

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise GeminiStoreError("Gemini polling timed out")
        return remaining

    def _wait(self, deadline: float, delay: float) -> None:
        remaining = self._remaining(deadline)
        if delay >= remaining:
            raise GeminiStoreError("Gemini polling timed out")
        self._sleep(delay)

    def _read[T](
        self, action: str, deadline: float, request: Callable[..., T], **kwargs: object,
    ) -> T:
        retries = 0
        while True:
            options = _http_options(min(_REQUEST_TIMEOUT, self._remaining(deadline)))
            try:
                result = _call(action, request, config={"http_options": options}, **kwargs)
            except GeminiStoreError as exc:
                if not exc.transient or retries == 2:
                    raise
                self._wait(deadline, max(2 ** retries, exc.retry_after or 0))
                retries += 1
            else:
                self._remaining(deadline)
                return result

    def verify_store(self) -> None:
        """Explicitly check access without creating or replacing a store."""
        store = self._read(
            "Get store", self._clock() + self._timeout,
            self._client.file_search_stores.get, name=self.store_id,
        )
        if not isinstance(store, types.FileSearchStore) or store.name != self.store_id:
            raise GeminiStoreError("Get store: unexpected resource name")

    def verify_documents(self, active: set[str], pending: set[str]) -> None:
        """Check identities across all pages. Counts alone cannot detect swapped documents."""
        missing = active.copy()
        try:
            documents = self._client.file_search_stores.documents.list(
                parent=self.store_id, config=types.ListDocumentsConfig(page_size=20),
            )
            for doc in documents:
                if not self._valid_document(doc.name):
                    raise GeminiStoreError("Unexpected remote identity")
                if doc.name in active:
                    if doc.state != types.DocumentState.STATE_ACTIVE:
                        raise GeminiStoreError("Inactive document")
                    missing.discard(doc.name)
                elif doc.name not in pending:
                    raise GeminiStoreError("Untracked document")
        except Exception:
            raise GeminiStoreError("Cannot reconcile store with database") from None
        if missing:
            raise GeminiStoreError("Missing active documents")

    def _valid_document(self, name: str | None) -> TypeGuard[str]:
        pattern = f"{self.store_id}/documents/{_ID}"
        return isinstance(name, str) and bool(re.fullmatch(pattern, name))

    def upload_and_wait(self, document: Document) -> IndexResult:
        """Submit once. Reconcile any failure using its progress before retrying."""
        data = _payload(document)
        progress = UploadProgress(self.store_id, document.article_id, document.content_hash)
        config = types.UploadToFileSearchStoreConfig(
            http_options=_http_options(),
            display_name=f"{document.article_id}.md",
            mime_type="text/markdown",
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=_MAX_TOKENS_PER_CHUNK,
                    max_overlap_tokens=_MAX_OVERLAP_TOKENS,
                ),
            ),
            custom_metadata=[
                types.CustomMetadata(key="article_id", string_value=str(document.article_id)),
                types.CustomMetadata(key="source_url", string_value=document.source_url),
                types.CustomMetadata(key="content_hash", string_value=document.content_hash),
            ],
        )
        chunks_estimated = estimate_chunks(document.markdown)
        submitted = False
        try:
            with _private_upload():
                operation = _call(
                    "Submit upload", self._client.file_search_stores.upload_to_file_search_store,
                    file_search_store_name=self.store_id, file=io.BytesIO(data), config=config,
                )
            submitted = True
            if not isinstance(operation, types.UploadToFileSearchStoreOperation):
                raise GeminiStoreError("Missing or invalid upload operation")
            deadline = self._clock() + self._timeout
            if operation.name:
                pattern = rf"(?:{self.store_id}/(?:upload/)?)?operations/[A-Za-z0-9_-]+"
                if not re.fullmatch(pattern, operation.name):
                    raise GeminiStoreError("Invalid upload operation name")
                progress = replace(progress, operation_name=operation.name)
                if self._on_progress:
                    _call("Record operation", lambda: self._on_progress(progress))
            name = self._wait_for_operation(operation, deadline)
            progress = replace(progress, remote_document_name=name)
            if self._on_progress:
                _call("Record document", lambda: self._on_progress(progress))
            self._wait_for_document(name, deadline)
        except GeminiStoreError as exc:
            exc.progress = progress
            rejected = not submitted and exc.status_code in (400, 401, 403, 404, 413, 415, 422)
            if not rejected and not isinstance(exc, _IndexingFailed):
                exc.upload_uncertain = True
                exc.add_note("Upload outcome uncertain. Reconcile before resubmitting.")
            raise
        return IndexResult(remote_document_name=name, chunks_estimated=chunks_estimated)

    def _wait_for_operation(
        self, operation: types.UploadToFileSearchStoreOperation, deadline: float,
    ) -> str:
        original_name = operation.name
        while True:
            if operation.error is not None:
                if not operation.done or operation.response is not None:
                    raise GeminiStoreError("Inconsistent upload operation result")
                code = operation.error.get("code")
                message = operation.error.get("message")
                if code is None:
                    if not isinstance(message, str) or not message.strip():
                        raise GeminiStoreError("Missing operation error details")
                elif type(code) is not int or code <= 0:
                    raise GeminiStoreError("Invalid operation error code")
                reason = {
                    7: "permission denied",
                    8: "quota or rate limit exceeded",
                    16: "authentication failed",
                }.get(code, "provider error")
                if isinstance(message, str) and "mime" in message.lower():
                    reason = "unsupported MIME type"
                failure = _IndexingFailed(f"Gemini indexing operation failed: {reason}")
                failure.global_failure = code in (7, 8, 16)
                raise failure
            if operation.done:
                break
            if not original_name:
                raise GeminiStoreError("Missing pending operation name")
            self._wait(deadline, self._interval)
            operation = self._read(
                "Get operation", deadline, self._client.operations.get, operation=operation,
            )
            if not isinstance(operation, types.UploadToFileSearchStoreOperation):
                raise GeminiStoreError("Missing or invalid polled operation")
            if operation.name != original_name:
                raise GeminiStoreError("Unexpected operation name")

        response = operation.response
        if not isinstance(response, types.UploadToFileSearchStoreResponse):
            raise GeminiStoreError("Missing or invalid upload response")
        if response.parent is not None and response.parent != self.store_id:
            raise GeminiStoreError("Unexpected upload parent")
        if not self._valid_document(response.document_name):
            raise GeminiStoreError("Missing or invalid remote document name")
        return response.document_name

    def _wait_for_document(self, name: str, deadline: float) -> None:
        while True:
            remote = self._read(
                "Get document", deadline, self._client.file_search_stores.documents.get,
                name=name,
            )
            if not isinstance(remote, types.Document) or remote.name != name:
                raise GeminiStoreError("Unexpected document name")
            if remote.state == types.DocumentState.STATE_ACTIVE:
                return
            if remote.state == types.DocumentState.STATE_FAILED:
                raise _IndexingFailed("Document indexing failed")
            if remote.state != types.DocumentState.STATE_PENDING:
                raise GeminiStoreError("Unknown document indexing state")
            self._wait(deadline, self._interval)

    def delete_document(self, document_name: str) -> None:
        """Delete one document and its chunks. HTTP 404 means already absent."""
        if not self._valid_document(document_name):
            raise ValueError("Invalid document name for this store")
        try:
            _call(
                "Delete document", self._client.file_search_stores.documents.delete,
                name=document_name,
                config=types.DeleteDocumentConfig(force=True, http_options=_http_options()),
            )
        except GeminiStoreError as exc:
            if exc.status_code != 404:
                raise
