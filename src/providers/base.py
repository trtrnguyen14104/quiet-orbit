import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

from src.models import Document, IndexResult, SyncRecord


def check_file_id(name: str) -> None:
    pattern = r"file[-_][A-Za-z0-9][A-Za-z0-9_-]*"
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        raise ValueError("Invalid OpenAI File ID")


@dataclass(frozen=True)
class UploadProgress:
    """Identifiers for reconciliation before considering another upload."""

    store_id: str
    article_id: int
    content_hash: str
    stage: str | None = None
    remote_document_name: str | None = None


def validate_document(document: Document) -> bytes:
    raw = document.markdown.encode("utf-8")
    if (type(document.article_id) is not int or document.article_id <= 0
            or document.path.name != f"{document.article_id}.md"
            or not document.markdown.strip() or not document.source_url
            or f"Article URL: {document.source_url}" not in document.markdown.splitlines()
            or hashlib.sha256(raw).hexdigest() != document.content_hash
            or document.path.read_bytes() != raw):
        raise ValueError("Invalid article, Markdown or digest")
    return raw


class VectorStoreError(RuntimeError):
    """Failure information safe for orchestration without parsing provider messages."""

    http_status: int | None = None
    progress: UploadProgress | None = None
    upload_uncertain = False
    global_failure = False


class VectorStore(Protocol):
    """Provider-independent document indexing contract."""

    @property
    def store_id(self) -> str:
        """Return the configured store resource name."""
        ...

    def verify_documents(self, active: dict[str, SyncRecord], pending: set[str],
                         recovering: set[str]) -> int: ...

    def upload_and_wait(self, document: Document, *, resume: UploadProgress | None = None) -> IndexResult:
        """Return after successful indexing or raise on failure or timeout."""
        ...

    def delete_document(self, document_name: str) -> None:
        """Detach this File ID from the configured store only."""
        ...
