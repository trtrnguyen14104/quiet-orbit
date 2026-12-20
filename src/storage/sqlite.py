import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator, Self

from src.models import Document, SyncRecord
from src.providers.base import UploadProgress, check_document


class SQLiteStateRepository:
    """Short local transactions. Only one sync job should manage a store at a time.

    To reconcile upload_recovery, verify the operation/document against its store,
    article and hash. For a confirmed active version, record its name and activate
    the matching SyncRecord. Only call confirm_failure after verified failure or
    absence. An intent without a remote ID is not proof of a rejected submission.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        if read_only:
            self._db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        if not read_only:
            try:
                self._initialize()
            except BaseException:
                self.close()
                raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield self._db

    def _initialize(self) -> None:
        with self._write() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS active (
                    store_id TEXT NOT NULL, article_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL, remote_document_name TEXT NOT NULL,
                    source_url TEXT NOT NULL, synced_at TEXT NOT NULL,
                    indexing_signature TEXT NOT NULL,
                    PRIMARY KEY (store_id, article_id),
                    UNIQUE (store_id, remote_document_name)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS pending_cleanup (
                    store_id TEXT NOT NULL, remote_document_name TEXT NOT NULL,
                    PRIMARY KEY (store_id, remote_document_name)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS upload_recovery (
                    store_id TEXT NOT NULL, article_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL, source_url TEXT NOT NULL,
                    indexing_signature TEXT NOT NULL, started_at TEXT NOT NULL,
                    operation_name TEXT, remote_document_name TEXT, indexed_at TEXT,
                    PRIMARY KEY (store_id, article_id)
                )
            """)

    def get(self, store_id: str, article_id: int) -> SyncRecord | None:
        row = self._db.execute(
            "SELECT * FROM active WHERE store_id=? AND article_id=?", (store_id, article_id)
        ).fetchone()
        if row is None:
            return None
        fields = dict(row)
        fields["synced_at"] = datetime.fromisoformat(row["synced_at"])
        return SyncRecord(**fields)

    def activate(self, record: SyncRecord) -> None:
        """Commit the new version, retire the old name and clear its upload intent."""
        store, article, name = record.store_id, record.article_id, record.remote_document_name
        check_document(store, name)
        with self._write() as db:
            previous = self.get(store, article)
            db.execute("""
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
            db.execute(
                "DELETE FROM pending_cleanup WHERE store_id=? AND remote_document_name=?",
                (store, name),
            )
            if previous and previous.remote_document_name != name:
                db.execute(
                    "INSERT OR IGNORE INTO pending_cleanup VALUES (?, ?)",
                    (store, previous.remote_document_name),
                )
            db.execute("""
                DELETE FROM upload_recovery WHERE store_id=? AND article_id=?
                    AND content_hash=? AND remote_document_name=? AND indexing_signature=?
            """, (store, article, record.content_hash, name, record.indexing_signature))

    def pending_cleanup(self, store_id: str) -> list[str]:
        return [row[0] for row in self._db.execute(
            "SELECT remote_document_name FROM pending_cleanup WHERE store_id=?", (store_id,)
        )]

    def can_delete(self, store_id: str, name: str) -> bool:
        check_document(store_id, name)
        return self._db.execute("""
            SELECT 1 FROM pending_cleanup WHERE store_id=?1 AND remote_document_name=?2
            AND NOT EXISTS (SELECT 1 FROM active WHERE store_id=?1 AND remote_document_name=?2)
            AND NOT EXISTS (
                SELECT 1 FROM upload_recovery WHERE store_id=?1 AND remote_document_name=?2
            )
        """, (store_id, name)).fetchone() is not None

    def acknowledge_cleanup(self, store_id: str, name: str) -> None:
        with self._write() as db:
            db.execute(
                "DELETE FROM pending_cleanup WHERE store_id=? AND remote_document_name=?",
                (store_id, name),
            )

    def begin_upload(self, store_id: str, document: Document, signature: str) -> None:
        """Reserve before the network call, even if no operation ID ever comes back."""
        with self._write() as db:
            db.execute("""
                INSERT INTO upload_recovery
                    (store_id, article_id, content_hash, source_url, indexing_signature, started_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (store_id, document.article_id, document.content_hash, document.source_url,
                  signature, datetime.now(UTC).isoformat()))

    def record_progress(self, progress: UploadProgress, *, indexed_at: datetime | None = None) -> None:
        if progress.remote_document_name is not None:
            check_document(progress.store_id, progress.remote_document_name)
        with self._write() as db:
            result = db.execute("""
                UPDATE upload_recovery SET operation_name=coalesce(?, operation_name),
                    remote_document_name=coalesce(?, remote_document_name),
                    indexed_at=coalesce(?, indexed_at)
                WHERE store_id=? AND article_id=? AND content_hash=?
            """, (progress.operation_name, progress.remote_document_name,
                  indexed_at.isoformat() if indexed_at else None,
                  progress.store_id, progress.article_id, progress.content_hash))
            if result.rowcount != 1:
                raise sqlite3.IntegrityError("No matching upload intent")

    def unresolved_uploads(self, store_id: str) -> set[int]:
        return {row[0] for row in self._db.execute(
            "SELECT article_id FROM upload_recovery WHERE store_id=?", (store_id,)
        )}

    def has_uncertain_uploads(self, store_id: str) -> bool:
        return self._db.execute(
            "SELECT 1 FROM upload_recovery WHERE store_id=? AND indexed_at IS NULL LIMIT 1",
            (store_id,),
        ).fetchone() is not None

    def confirm_failure(self, store_id: str, article_id: int, name: str | None = None) -> None:
        """Release only a definitively failed upload. A failed document may still exist."""
        with self._write() as db:
            if name is not None:
                check_document(store_id, name)
                db.execute("""
                    INSERT OR IGNORE INTO pending_cleanup
                    SELECT ?, ? WHERE NOT EXISTS (
                        SELECT 1 FROM active WHERE store_id=? AND remote_document_name=?
                    )
                """, (store_id, name, store_id, name))
            db.execute(
                "DELETE FROM upload_recovery WHERE store_id=? AND article_id=?",
                (store_id, article_id),
            )
