from typing import Protocol

from src.models import Document, IndexResult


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
