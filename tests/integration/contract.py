"""Executed over stdin only by run.py, against a disposable Docker database."""

import os
import sys
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import psycopg

from src.config import database_options
from src.indexing.detector import ChangeDetector
from src.models import Document, RunSummary, SyncRecord
from src.providers.base import UploadProgress
from src.reporting import report_payload
from src.storage.base import StateError
from src.storage.postgres import PostgresStateRepository as State

URL = os.environ["T12_TEST_URL"]
assert database_options(URL)["host"] == "db"
STORE = "fileSearchStores/contract"
DOC = Document(2**63 - 1, "body", Path("doc.md"), "url", "hash")
OLD = SyncRecord(STORE, DOC.article_id, DOC.content_hash, STORE + "/documents/old",
                 "url", datetime.now(UTC), ChangeDetector({}).indexing_signature)
NEW = replace(OLD, remote_document_name=STORE + "/documents/new", content_hash="new")
PROGRESS = UploadProgress(STORE, DOC.article_id, DOC.content_hash, "operations/test",
                          OLD.remote_document_name)


class Contract(unittest.TestCase):
    def test_00_empty_read_only(self):
        with State(URL, STORE, read_only=True) as db:
            self.assertFalse(db.schema_ready)
            self.assertEqual(db._db.execute("SHOW transaction_read_only").fetchone(), ("on",))
            with self.assertRaises(StateError):
                db.activate(OLD)
            self.assertIsNone(db._db.execute("SELECT to_regclass('active')").fetchone()[0])

    def setUp(self):
        if self._testMethodName != "test_00_empty_read_only":
            with State(URL, STORE) as db:
                db._db.execute("TRUNCATE active, pending_cleanup, upload_recovery, sync_runs")

    def test_persistence_and_detection(self):
        other = STORE + "-second"
        with State(URL, STORE) as db, State(URL, other) as second:
            db.activate(OLD)
            second.activate(replace(NEW, store_id=other, remote_document_name=other + "/documents/b"))
        with State(URL, STORE) as db:
            record = db.get(STORE, DOC.article_id)
            self.assertEqual(record, OLD)
            self.assertEqual(record.synced_at.utcoffset().total_seconds(), 0)
            self.assertEqual(db.get(other, DOC.article_id).content_hash, "new")
            self.assertEqual(ChangeDetector({}).detect(DOC, record), "skipped")
            self.assertEqual(ChangeDetector({"size": 2}).detect(DOC, record), "updated")
            self.assertEqual(ChangeDetector({}).detect(replace(DOC, content_hash="b"), record), "updated")
            self.assertEqual(db._db.info.transaction_status, psycopg.pq.TransactionStatus.IDLE)

    def test_activation_rollback(self):
        with State(URL, STORE) as db:
            db.activate(OLD)
            db._db.execute("ALTER TABLE pending_cleanup ADD CONSTRAINT fail CHECK (false)")
            try:
                with self.assertRaises(StateError):
                    db.activate(NEW)
                self.assertEqual(db.get(STORE, OLD.article_id), OLD)
                self.assertFalse(db.pending_cleanup(STORE))
            finally:
                db._db.execute("ALTER TABLE pending_cleanup DROP CONSTRAINT fail")

    def test_recovery_cleanup(self):
        with State(URL, STORE) as db:
            db.activate(OLD)
            db.activate(NEW)
            db.confirm_failure(STORE, 1, OLD.remote_document_name)
            db.begin_upload(STORE, DOC, "sig")
            db.record_progress(PROGRESS)
        with State(URL, STORE) as db:
            self.assertTrue(db.has_uncertain_uploads(STORE))
            self.assertEqual(db.unresolved_uploads(STORE), {DOC.article_id})
            self.assertEqual(db.pending_cleanup(STORE), [OLD.remote_document_name])
            self.assertFalse(db.can_delete(STORE, OLD.remote_document_name))
            self.assertEqual(db._db.execute("SELECT operation_name FROM upload_recovery").fetchone(),
                             ("operations/test",))
            with self.assertRaises(StateError):
                db.begin_upload(STORE, DOC, "sig")
            db.confirm_failure(STORE, DOC.article_id)
            self.assertTrue(db.can_delete(STORE, OLD.remote_document_name))
            db._db.execute("INSERT INTO pending_cleanup VALUES (%s,%s)", (STORE, NEW.remote_document_name))
            self.assertFalse(db.can_delete(STORE, NEW.remote_document_name))
            db.acknowledge_cleanup(STORE, OLD.remote_document_name)
            self.assertFalse(db.can_delete(STORE, OLD.remote_document_name))

    def test_lock_and_loss(self):
        with State(URL, STORE) as db:
            with self.assertRaisesRegex(StateError, "Another"):
                State(URL, STORE)
            db._db.execute("SELECT pg_advisory_unlock_all()")
            with State(URL, STORE):
                with self.assertRaises(StateError):
                    db.begin_upload(STORE, DOC, "sig")
                with self.assertRaises(StateError):
                    db.can_delete(STORE, OLD.remote_document_name)
                with self.assertRaises(StateError):
                    db.activate(NEW)

    def test_report(self):
        now = datetime.now(UTC)
        summary = RunSummary(str(uuid4()), now, now, status="incomplete")
        payload = report_payload(summary, {})
        with State(URL, STORE) as db:
            db.save_report(payload)
        with State(URL, STORE, read_only=True) as db:
            self.assertEqual(db.read_report(UUID(summary.run_id)), payload)
            with self.assertRaises(StateError):
                db.save_report(payload)

    def test_connection_failure(self):
        with self.assertRaises(StateError) as failure:
            State(URL.replace("@db/", "@db:1/"), STORE)
        self.assertNotIn(database_options(URL)["password"], str(failure.exception))


if __name__ == "__main__":
    unittest.main(argv=["contract"], testRunner=unittest.TextTestRunner(stream=sys.stdout))
