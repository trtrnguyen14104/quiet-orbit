import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from src.models import SyncRecord
from src.storage.sqlite import SQLiteStateRepository


STORE = "fileSearchStores/test"
OLD = SyncRecord(STORE, 1, "hash", STORE + "/documents/old", "url", datetime.now(UTC), "v1")
NEW = replace(OLD, content_hash="changed", remote_document_name=STORE + "/documents/new")


def test_initialization_persistence_and_store_isolation(tmp_path):
    path = tmp_path / "nested" / "sync.sqlite3"
    other = "fileSearchStores/other"
    second = replace(OLD, store_id=other, remote_document_name=other + "/documents/old")
    with SQLiteStateRepository(path) as repo:
        assert repo.get(STORE, 1) is None
        repo.activate(OLD)
        repo.activate(second)
    with SQLiteStateRepository(path) as repo:
        assert repo.get(STORE, 1) == OLD
        repo.activate(NEW)
        repo.activate(NEW)
    with SQLiteStateRepository(path) as repo:
        assert repo.get(STORE, 1) == NEW
        assert repo.get(other, 1) == second
        assert repo.pending_cleanup(other) == []
        repo.acknowledge_cleanup(other, OLD.remote_document_name)
        assert repo.pending_cleanup(STORE) == [OLD.remote_document_name]
        assert repo.can_delete(STORE, OLD.remote_document_name)
        repo.acknowledge_cleanup(STORE, OLD.remote_document_name)
        assert repo.pending_cleanup(STORE) == []
    repo.close()


def test_activation_rollback(tmp_path):
    path = tmp_path / "sync.sqlite3"
    with SQLiteStateRepository(path) as repo:
        repo.activate(OLD)
        with sqlite3.connect(path) as db:
            db.execute("""
                CREATE TRIGGER abort_cleanup BEFORE INSERT ON pending_cleanup
                BEGIN SELECT RAISE(ABORT, 'stop'); END
            """)
        db.close()
        with pytest.raises(sqlite3.IntegrityError):
            repo.activate(NEW)
        assert repo.get(STORE, 1) == OLD
        assert not repo.pending_cleanup(STORE)


def test_reactivation_and_duplicate_cleanup_protection(tmp_path):
    path = tmp_path / "sync.sqlite3"
    with SQLiteStateRepository(path) as repo:
        repo.activate(OLD)
        repo.activate(NEW)
        repo.confirm_failure(STORE, 2, OLD.remote_document_name)
        assert repo.pending_cleanup(STORE) == [OLD.remote_document_name]
        repo.activate(replace(OLD, article_id=2))
        assert repo.pending_cleanup(STORE) == []
        with sqlite3.connect(path) as db:
            db.execute("INSERT INTO pending_cleanup VALUES (?, ?)", (STORE, OLD.remote_document_name))
        db.close()
        assert not repo.can_delete(STORE, OLD.remote_document_name)
        assert not repo.can_delete(STORE, NEW.remote_document_name)


@pytest.mark.parametrize("name", ["files/account", "fileSearchStores/test2/documents/old",
                                  STORE + "/documents/..", STORE + "/documents/x/y"])
def test_reject_foreign_or_unsafe_documents(tmp_path, name):
    with SQLiteStateRepository(tmp_path / "sync.sqlite3") as repo:
        with pytest.raises(ValueError):
            repo.activate(replace(OLD, remote_document_name=name))
        with pytest.raises(ValueError):
            repo.can_delete(STORE, name)


def test_read_only_never_creates_or_changes_database(tmp_path):
    path = tmp_path / "state #1.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        SQLiteStateRepository(path, read_only=True)
    assert not path.exists()
    with SQLiteStateRepository(path) as repo:
        repo.activate(OLD)
    with SQLiteStateRepository(path, read_only=True) as repo:
        assert repo.get(STORE, 1) == OLD
        with pytest.raises(sqlite3.OperationalError):
            repo.activate(NEW)
