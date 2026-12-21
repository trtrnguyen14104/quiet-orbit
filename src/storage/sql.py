from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import Protocol

from src.models import Document, SyncRecord
from src.providers.base import UploadProgress, check_file_id
from src.storage.base import StateError


class Cursor(Protocol):
    @property
    def rowcount(self) -> int: ...
    def fetchone(self): ...
    def __iter__(self): ...


class SQLState(ABC):
    """Shared transactions and parameterized statements using qmark placeholders."""

    @abstractmethod
    def _write(self, store_id: str) -> AbstractContextManager[None]: ...

    @abstractmethod
    def _execute(self, query: str, params: tuple) -> Cursor: ...

    def get(self, store_id: str, article_id: int) -> SyncRecord | None:
        row = self._execute(
            """SELECT article_id, content_hash, remote_document_name, source_url, synced_at,
            indexing_signature FROM active WHERE store_id=? AND article_id=?""",
            (store_id, article_id),
        ).fetchone()
        if row is None:
            return None
        article, digest, name, url, timestamp, signature = row
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        return SyncRecord(store_id, article, digest, name, url, timestamp, signature)

    def active_records(self, store_id: str) -> dict[str, SyncRecord]:
        rows = self._execute("""
            SELECT article_id, content_hash, remote_document_name, source_url, synced_at,
                   indexing_signature FROM active WHERE store_id=?
        """, (store_id,))
        return {name: SyncRecord(store_id, article, digest, name, url,
                                 datetime.fromisoformat(at) if isinstance(at, str) else at, signature)
                for article, digest, name, url, at, signature in rows}

    def recovery(self, store_id: str) -> dict[int, tuple[UploadProgress, str, bool]]:
        # Keep the existing nullable operation_name column for the upload stage.
        rows = self._execute("""
            SELECT article_id, content_hash, operation_name, remote_document_name,
                   indexing_signature, indexed_at FROM upload_recovery WHERE store_id=?
        """, (store_id,))
        return {article: (UploadProgress(store_id, article, digest, stage, name),
                          signature, indexed is not None)
                for article, digest, stage, name, signature, indexed in rows}

    def adopt(self, record: SyncRecord, *, dry_run: bool) -> str:
        store = record.store_id
        check_file_id(record.remote_document_name)

        def inspect() -> str:
            if self.pending_cleanup(store) or self.unresolved_uploads(store):
                raise StateError("Pending cleanup or recovery")
            active = self.active_records(store)
            if active:
                existing = active.get(record.remote_document_name)
                if len(active) == 1 and existing and (
                    existing.article_id, existing.content_hash, existing.source_url,
                    existing.indexing_signature
                ) == (record.article_id, record.content_hash, record.source_url,
                      record.indexing_signature):
                    return "already adopted"
                raise StateError("Conflicting active state")
            return "ready"

        if dry_run:
            return inspect()
        with self._write(store):
            status = inspect()
            if status == "ready":
                self._execute("""
                    INSERT INTO active (store_id, article_id, content_hash, remote_document_name,
                                        source_url, synced_at, indexing_signature)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (store, record.article_id, record.content_hash, record.remote_document_name,
                      record.source_url, record.synced_at.isoformat(), record.indexing_signature))
                return "adopted"
            return status

    def activate(self, record: SyncRecord) -> None:
        """Commit the new version, retire the old name and clear its upload intent."""
        store, article, name = record.store_id, record.article_id, record.remote_document_name
        check_file_id(name)
        with self._write(store):
            previous = self.get(store, article)
            self._execute("""
                INSERT INTO active (store_id, article_id, content_hash, remote_document_name,
                                    source_url, synced_at, indexing_signature)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(store_id, article_id) DO UPDATE SET
                    content_hash=excluded.content_hash,
                    remote_document_name=excluded.remote_document_name,
                    source_url=excluded.source_url, synced_at=excluded.synced_at,
                    indexing_signature=excluded.indexing_signature
            """, (store, article, record.content_hash, name, record.source_url,
                  record.synced_at.isoformat(), record.indexing_signature))
            self._execute(
                "DELETE FROM pending_cleanup WHERE store_id=? AND remote_document_name=?",
                (store, name),
            )
            if previous and previous.remote_document_name != name:
                self._execute(
                    "INSERT INTO pending_cleanup VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (store, previous.remote_document_name),
                )
            self._execute("""
                DELETE FROM upload_recovery WHERE store_id=? AND article_id=?
                    AND content_hash=? AND remote_document_name=? AND indexing_signature=?
            """, (store, article, record.content_hash, name, record.indexing_signature))

    def pending_cleanup(self, store_id: str) -> list[str]:
        return [row[0] for row in self._execute(
            "SELECT remote_document_name FROM pending_cleanup WHERE store_id=?", (store_id,)
        )]

    def can_delete(self, store_id: str, name: str) -> bool:
        check_file_id(name)
        return self._execute("""
            SELECT 1 FROM pending_cleanup WHERE store_id=? AND remote_document_name=?
            AND NOT EXISTS (SELECT 1 FROM active WHERE store_id=? AND remote_document_name=?)
            AND NOT EXISTS (
                SELECT 1 FROM upload_recovery WHERE store_id=? AND remote_document_name=?
            )
        """, (store_id, name) * 3).fetchone() is not None

    def acknowledge_cleanup(self, store_id: str, name: str) -> None:
        with self._write(store_id):
            self._execute(
                "DELETE FROM pending_cleanup WHERE store_id=? AND remote_document_name=?",
                (store_id, name),
            )

    def begin_upload(self, store_id: str, document: Document, signature: str) -> None:
        """Reserve before the network call, even if no File ID ever comes back."""
        with self._write(store_id):
            self._execute("""
                INSERT INTO upload_recovery
                    (store_id, article_id, content_hash, source_url, indexing_signature, started_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (store_id, document.article_id, document.content_hash, document.source_url,
                  signature, datetime.now(UTC).isoformat()))

    def record_progress(self, progress: UploadProgress, *, indexed_at: datetime | None = None) -> None:
        if progress.remote_document_name is not None:
            check_file_id(progress.remote_document_name)
        with self._write(progress.store_id):
            result = self._execute("""
                UPDATE upload_recovery SET operation_name=coalesce(?, operation_name),
                    remote_document_name=coalesce(?, remote_document_name),
                    indexed_at=coalesce(?, indexed_at)
                WHERE store_id=? AND article_id=? AND content_hash=?
                    AND (remote_document_name IS NULL OR remote_document_name=?)
            """, (progress.stage, progress.remote_document_name,
                  indexed_at.isoformat() if indexed_at else None,
                  progress.store_id, progress.article_id, progress.content_hash, progress.remote_document_name))
            if result.rowcount != 1:
                raise StateError("No matching upload intent")

    def unresolved_uploads(self, store_id: str) -> set[int]:
        return {row[0] for row in self._execute(
            "SELECT article_id FROM upload_recovery WHERE store_id=?", (store_id,)
        )}

    def has_uncertain_uploads(self, store_id: str) -> bool:
        return self._execute(
            "SELECT 1 FROM upload_recovery WHERE store_id=? AND indexed_at IS NULL LIMIT 1",
            (store_id,),
        ).fetchone() is not None

    def confirm_failure(self, store_id: str, article_id: int, name: str | None = None) -> None:
        """Release only a definitively failed upload. A failed document may still exist."""
        with self._write(store_id):
            if name is not None:
                check_file_id(name)
                self._execute("""
                    INSERT INTO pending_cleanup
                    SELECT ?, ? WHERE NOT EXISTS (
                        SELECT 1 FROM active WHERE store_id=? AND remote_document_name=?
                    ) ON CONFLICT DO NOTHING
                """, (store_id, name, store_id, name))
            self._execute(
                "DELETE FROM upload_recovery WHERE store_id=? AND article_id=?",
                (store_id, article_id),
            )
