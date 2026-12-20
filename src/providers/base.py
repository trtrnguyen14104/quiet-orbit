import re
from dataclasses import dataclass
from typing import Protocol

from src.models import Document, IndexResult


def check_document(store_id: str, name: str) -> None:
    pattern = rf"{re.escape(store_id)}/documents/[A-Za-z0-9_-]+"
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        raise ValueError("Document does not belong to this store")


@dataclass(frozen=True)
class UploadProgress:
    """Identifiers for reconciliation before considering another upload."""

    store_id: str
    article_id: int
    content_hash: str
    operation_name: str | None = None
    remote_document_name: str | None = None


class VectorStoreError(RuntimeError):
    """Failure information safe for orchestration without parsing provider messages."""

    progress: UploadProgress | None = None
    upload_uncertain = False
    global_failure = False


class VectorStore(Protocol):
    """Provider-independent document indexing contract."""

    @property
    def store_id(self) -> str:
        """Return the configured store resource name."""
        ...

    def upload_and_wait(self, document: Document) -> IndexResult:
        """Return after successful indexing or raise on failure or timeout."""
        ...

    def delete_document(self, document_name: str) -> None:
        """Delete the specified document from this store by its full resource name."""
        ...
