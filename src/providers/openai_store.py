"""OpenAI Files and Vector Store Files. Only associations are retired."""

import hashlib
import logging
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Self

import openai

from src.config import valid_store_id
from src.indexing.chunking import chunking_strategy, estimate_chunks, remote_strategy
from src.indexing.detector import ChangeDetector
from src.models import Document, IndexResult, SyncRecord
from src.providers.base import UploadProgress, VectorStoreError, check_file_id, validate_document


# Even with OPENAI_LOG=debug, keep request and response details out of job logs.
logging.getLogger("openai").setLevel(logging.WARNING)


def _require(condition, message):
    if not condition:
        raise VectorStoreError(message)


def _attributes(doc: Document | SyncRecord) -> dict[str, str]:
    return dict(article_id=str(doc.article_id), source_url=doc.source_url,
                content_hash=doc.content_hash)


def _identity(item, store_id, file_id):
    check_file_id(item.id)
    _require((item.vector_store_id, item.id) == (store_id, file_id), "Association mismatch")


def _file(file, file_id, filename, size):
    _require(file.id == file_id and file.filename == filename and file.bytes == size
             and file.purpose == "user_data" and file.status != "error", "File metadata mismatch")


def _completed(item, doc):
    _require(item.status == "completed", "Indexing incomplete")
    _require(item.attributes == _attributes(doc), "File attributes mismatch")
    _require(item.chunking_strategy and item.chunking_strategy.model_dump() == remote_strategy(),
             "Effective chunking mismatch")


@contextmanager
def _safe():
    """Never propagate SDK response bodies, request headers or callback details."""
    try:
        yield
    except VectorStoreError:
        raise
    except openai.APIStatusError as exc:
        code = exc.status_code
        message = {400: "Invalid request", 401: "Authentication failed", 403: "Access denied",
                   404: "Resource missing", 415: "Unsupported content",
                   429: "Quota or rate limit exceeded"}.get(code, "API failure")
        error = VectorStoreError(message)
        error.http_status = code
        error.global_failure = code not in (400, 413, 415, 422)
        error.upload_uncertain = code not in (400, 401, 403, 404, 413, 415, 422, 429)
        raise error from None
    except Exception:
        error = VectorStoreError("Unconfirmed OpenAI request or progress write")
        error.global_failure = error.upload_uncertain = True
        raise error from None


class OpenAIVectorStore:
    def __init__(self, api_key: str, store_id: str, *, on_progress: Callable[[UploadProgress], None],
                 client: openai.OpenAI | None = None):
        if not valid_store_id(store_id):
            raise ValueError("Invalid Vector Store ID")
        self.store_id = store_id
        self._progress = on_progress
        self._owned = client is None
        self._client = client or openai.OpenAI(api_key=api_key, base_url="https://api.openai.com/v1",
                                               timeout=30, max_retries=0)
        self._write = self._client.with_options(max_retries=0, timeout=30)
        self._read = self._client.with_options(max_retries=2, timeout=30)
        self._files = self._read.vector_stores.files

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._owned:
            self._client.close()

    def verify_store(self):
        with _safe():
            store = self._read.vector_stores.retrieve(self.store_id)
            _require(store.id == self.store_id and store.status in ("completed", "in_progress")
                     and (store.expires_at is None or store.expires_at > time.time()),
                     "Store unavailable")
            counts = store.file_counts
            _require((counts.total > 0 or store.status == "completed")
                     and counts.total == counts.completed + counts.failed + counts.cancelled
                     + counts.in_progress, "Inconsistent store counts")
            return store

    def verify_documents(self, active: dict[str, SyncRecord], pending: set[str],
                         recovering: set[str]) -> int:
        """Read the full paginated inventory, allowing only known transient differences."""
        with _safe():
            store = self.verify_store()
            _require(not (active.keys() & (pending | recovering) or pending & recovering),
                     "Conflicting file ownership")
            signature = ChangeDetector(chunking_strategy()).indexing_signature
            seen = set()
            counts = Counter()
            for item in self._files.list(vector_store_id=self.store_id, limit=100):
                _identity(item, self.store_id, item.id)
                _require(item.id not in seen, "Duplicate association")
                seen.add(item.id)
                counts[item.status] += 1
                if item.id in active:
                    record = active[item.id]
                    _require(record.store_id == self.store_id and record.remote_document_name == item.id
                             and item.status == "completed" and item.attributes == _attributes(record),
                             "Active file mismatch")
                    if record.indexing_signature == signature:
                        _completed(item, record)
                else:
                    _require(item.id in pending or item.id in recovering, "Unknown association")
            totals = store.file_counts
            _require(active.keys() <= seen and len(seen) == totals.total and all(
                counts[key] == getattr(totals, key)
                for key in ("completed", "in_progress", "failed", "cancelled")
            ), "Inconsistent inventory")
            return store.usage_bytes

    def _lookup(self, file_id):
        try:
            item = self._files.retrieve(file_id, vector_store_id=self.store_id)
        except openai.NotFoundError:
            return None
        _identity(item, self.store_id, file_id)
        return item

    def upload_and_wait(self, document: Document, *, resume: UploadProgress | None = None) -> IndexResult:
        raw = validate_document(document)
        estimate = estimate_chunks(document.markdown)
        key = self.store_id, document.article_id, document.content_hash
        progress = resume
        terminal = False
        try:
            with _safe():
                if resume:
                    _require(key == (resume.store_id, resume.article_id, resume.content_hash),
                             "Recovery mismatch")
                    fid = resume.remote_document_name
                    check_file_id(fid)
                    file = self._read.files.retrieve(fid)
                else:
                    file = self._write.files.create(
                        purpose="user_data", file=(document.path.name, raw, "text/markdown"))
                    fid = file.id
                    check_file_id(fid)
                    progress = UploadProgress(*key, "uploaded", fid)
                    self._progress(progress)
                _file(file, fid, document.path.name, len(raw))
                item = self._lookup(fid) if resume else None
                if item is None:
                    # Never replay a POST whose response may have been lost.
                    _require(progress.stage == "uploaded", "Unconfirmed attachment")
                    progress = UploadProgress(*key, "attaching", fid)
                    self._progress(progress)
                    try:
                        linked = self._write.vector_stores.files.create(
                            vector_store_id=self.store_id, file_id=fid,
                            attributes=_attributes(document), chunking_strategy=remote_strategy())
                    except openai.APIStatusError as exc:
                        if exc.status_code in (401, 403, 429):
                            # Explicit rejection. Recheck the association on the next run.
                            progress = UploadProgress(*key, "uploaded", fid)
                        raise
                    _identity(linked, self.store_id, fid)
                    progress = UploadProgress(*key, "attached", fid)
                    self._progress(progress)
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if item is None:
                        item = self._lookup(fid)
                    if item is not None:
                        if item.status in ("failed", "cancelled"):
                            terminal = True
                            raise VectorStoreError("Indexing failed or cancelled")
                        if item.status == "completed":
                            _completed(item, document)
                            return IndexResult(fid, chunks_estimated=estimate)
                        _require(item.status == "in_progress", "Unknown indexing state")
                    time.sleep(2)
                    item = None
                raise VectorStoreError("Indexing timed out")
        except VectorStoreError as exc:
            exc.progress = progress
            if progress:
                exc.upload_uncertain = not terminal
            raise

    def verify_existing(self, file_id: str, article_id: int, digest: str, locale: str) -> str:
        """Verify parsed Markdown against an independently supplied historical hash."""
        with _safe():
            check_file_id(file_id)
            file = self._read.files.retrieve(file_id)
            item = self._lookup(file_id)
            _require(item and item.status == "completed", "Missing completed association")
            pages = self._files.content(file_id, vector_store_id=self.store_id)
            texts = []
            for page in pages.iter_pages():
                _require(page.has_next_page() or not (getattr(page, "has_more", False)
                         or getattr(page, "next_page", None)), "Incomplete parsed content")
                texts.extend(part.text for part in page.data if part.type == "text")
            markdown = "".join(texts)
            raw = markdown.encode("utf-8")
            _require(hashlib.sha256(raw).hexdigest() == digest, "Parsed Markdown mismatch")
            filename = f"{article_id}.md"
            _file(file, file_id, filename, len(raw))
            url = item.attributes["source_url"]
            prefix = f"https://support.optisigns.com/hc/{locale}/articles/{article_id}"
            _require((url == prefix or url.startswith(prefix + "-"))
                     and markdown.splitlines()[2] == f"Article URL: {url}", "Unexpected source")
            _completed(item, Document(article_id, markdown, Path(filename), url, digest))
            return url

    def delete_document(self, document_name: str) -> None:
        with _safe():
            check_file_id(document_name)
            self.verify_store()
            if self._lookup(document_name) is None:
                # A missing GET alone can also mean a temporarily inconsistent view.
                store = self.verify_store()
                names = set()
                for item in self._files.list(vector_store_id=self.store_id, limit=100):
                    _identity(item, self.store_id, item.id)
                    names.add(item.id)
                _require(len(names) == store.file_counts.total and document_name not in names,
                         "Detach not confirmed")
                return
            result = self._write.vector_stores.files.delete(document_name,
                                                            vector_store_id=self.store_id)
            _require(result.id == document_name and result.deleted is True, "Detach not confirmed")
