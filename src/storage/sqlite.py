import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Self

from src.storage.sql import SQLState


class SQLiteStateRepository(SQLState):
    """Short local transactions. Only one sync job should manage a store at a time.

    To reconcile upload_recovery, verify the File and association against its store,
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
    def _write(self, store_id: str | None = None) -> Iterator[None]:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield

    def _initialize(self) -> None:
        with self._write():
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS active (
                    store_id TEXT NOT NULL, article_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL, remote_document_name TEXT NOT NULL,
                    source_url TEXT NOT NULL, synced_at TEXT NOT NULL,
                    indexing_signature TEXT NOT NULL,
                    PRIMARY KEY (store_id, article_id),
                    UNIQUE (store_id, remote_document_name)
                )
            """)
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS pending_cleanup (
                    store_id TEXT NOT NULL, remote_document_name TEXT NOT NULL,
                    PRIMARY KEY (store_id, remote_document_name)
                )
            """)
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS upload_recovery (
                    store_id TEXT NOT NULL, article_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL, source_url TEXT NOT NULL,
                    indexing_signature TEXT NOT NULL, started_at TEXT NOT NULL,
                    operation_name TEXT, remote_document_name TEXT, indexed_at TEXT,
                    PRIMARY KEY (store_id, article_id)
                )
            """)

    def _execute(self, query: str, params: tuple) -> sqlite3.Cursor:
        return self._db.execute(query, params)
