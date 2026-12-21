import hashlib
from contextlib import contextmanager
from typing import Iterator, Self
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from src.config import database_options
from src.storage.base import StateError
from src.storage.sql import SQLState


_SCHEMA = """
CREATE TABLE IF NOT EXISTS active (
    store_id text NOT NULL, article_id bigint NOT NULL,
    content_hash text NOT NULL, remote_document_name text NOT NULL,
    source_url text NOT NULL, synced_at timestamptz NOT NULL,
    indexing_signature text NOT NULL,
    PRIMARY KEY (store_id, article_id),
    UNIQUE (store_id, remote_document_name)
);
CREATE TABLE IF NOT EXISTS pending_cleanup (
    store_id text NOT NULL, remote_document_name text NOT NULL,
    PRIMARY KEY (store_id, remote_document_name)
);
CREATE TABLE IF NOT EXISTS upload_recovery (
    store_id text NOT NULL, article_id bigint NOT NULL,
    content_hash text NOT NULL, source_url text NOT NULL,
    indexing_signature text NOT NULL, started_at timestamptz NOT NULL,
    operation_name text, remote_document_name text, indexed_at timestamptz,
    PRIMARY KEY (store_id, article_id)
);
CREATE TABLE IF NOT EXISTS sync_runs (
    run_id uuid PRIMARY KEY, store_id text NOT NULL,
    started_at timestamptz NOT NULL, finished_at timestamptz NOT NULL,
    status text NOT NULL, report jsonb NOT NULL
);
"""


class PostgresStateRepository(SQLState):
    """One direct, non-reconnecting session per run. Closing releases its store lock."""

    def __init__(self, url: str, store_id: str, *, read_only: bool = False) -> None:
        self._store = store_id
        self._key = int.from_bytes(hashlib.sha256(store_id.encode()).digest()[:8], signed=True)
        self._read_only = read_only
        try:
            self._db = psycopg.connect(
                **database_options(url), autocommit=True, connect_timeout=10,
            )
        except (psycopg.Error, ValueError):
            raise StateError("PostgreSQL connection failed. Check DATABASE_URL and TLS") from None
        try:
            self._execute("SET TIME ZONE 'UTC'")
            if read_only:
                self._execute("SET default_transaction_read_only = on")
                self.schema_ready = self._execute("""
                    SELECT to_regclass('active') IS NOT NULL
                       AND to_regclass('upload_recovery') IS NOT NULL
                """).fetchone()[0]
            else:
                if not store_id:
                    raise StateError("Missing target store")
                if not self._execute("SELECT pg_try_advisory_lock(?)", (self._key,)).fetchone()[0]:
                    raise StateError("Another synchronization owns this store")
                # Serialize first-time DDL across stores using the separate two-int key space.
                with self._write(store_id):
                    self._execute("SELECT pg_advisory_xact_lock(17012, 1)")
                    self._db.execute(_SCHEMA)
                self.schema_ready = True
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def _execute(self, query: str, params: tuple = ()) -> psycopg.Cursor:
        try:
            return self._db.execute(query.replace("?", "%s"), params)
        except psycopg.Error:
            raise StateError("PostgreSQL statement failed") from None

    def _require_lock(self, store_id: str) -> None:
        if self._read_only or store_id != self._store or not self._execute("""
            SELECT 1 FROM pg_locks
            WHERE locktype='advisory' AND pid=pg_backend_pid() AND granted
              AND mode='ExclusiveLock' AND objsubid=1
              AND classid::bigint=? AND objid::bigint=?
        """, ((self._key >> 32) & 0xffffffff, self._key & 0xffffffff)).fetchone():
            raise StateError("Store lock required")

    @contextmanager
    def _write(self, store_id: str) -> Iterator[None]:
        try:
            with self._db.transaction():
                self._require_lock(store_id)
                yield
        except psycopg.Error:
            raise StateError("PostgreSQL transaction failed") from None

    def can_delete(self, store_id: str, name: str) -> bool:
        self._require_lock(store_id)
        return super().can_delete(store_id, name)

    def active_names(self) -> set[str]:
        return {row[0] for row in self._execute(
            "SELECT remote_document_name FROM active WHERE store_id=?", (self._store,)
        )}

    def save_report(self, report: dict) -> None:
        with self._write(self._store):
            self._execute("""
                INSERT INTO sync_runs (run_id, store_id, started_at, finished_at, status, report)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (report["run_id"], self._store, report["started_at"], report["finished_at"],
                  report["status"], Jsonb(report)))

    def read_report(self, run_id: UUID | None = None) -> dict:
        row = self._execute("""
            SELECT report FROM sync_runs WHERE store_id=? AND (?::uuid IS NULL OR run_id=?)
            ORDER BY finished_at DESC LIMIT 1
        """, (self._store, run_id, run_id)).fetchone()
        if not row:
            raise StateError("No matching execution report")
        return row[0]
