"""Adopt one previously verified, indexed Markdown file without an upload."""

import argparse
import sys
from contextlib import ExitStack
from datetime import UTC, datetime

from src.config import load_config
from src.indexing.chunking import chunking_strategy
from src.indexing.detector import ChangeDetector
from src.models import SyncRecord
from src.providers.openai_store import OpenAIVectorStore
from src.storage.postgres import PostgresStateRepository
from src.storage.sql import SQLState
from src.storage.sqlite import SQLiteStateRepository


def adopt(store: OpenAIVectorStore, state: SQLState | None, *, file_id: str, article_id: int,
          sha256: str, locale: str, dry_run: bool) -> str:
    if not 0 < article_id < 2**63:
        raise ValueError("Invalid article ID")
    store.verify_store()
    url = store.verify_existing(file_id, article_id, sha256, locale)
    record = SyncRecord(store.store_id, article_id, sha256, file_id, url, datetime.now(UTC),
                        ChangeDetector(chunking_strategy()).indexing_signature)
    store.verify_documents({file_id: record}, set(), set())
    if state is None:
        if not dry_run:
            raise ValueError("Missing state")
        return "verified, database schema absent"
    return state.adopt(record, dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file-id", required=True)
    parser.add_argument("--article-id", required=True, type=int)
    parser.add_argument("--sha256", required=True, help="Verified historical Markdown digest")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_config()
        sid = config.vector_store_id
        with ExitStack() as stack:
            state = None
            if config.database_url:
                db = stack.enter_context(PostgresStateRepository(
                    config.database_url, sid, read_only=args.dry_run, lock=True))
                if db.schema_ready:
                    state = db
            else:
                path = config.data_dir / "sync.sqlite3"
                if path.exists() or not args.dry_run:
                    state = stack.enter_context(SQLiteStateRepository(path, read_only=args.dry_run))
            store = stack.enter_context(OpenAIVectorStore(
                config.api_key, sid, on_progress=lambda _: None))
            result = adopt(store, state, file_id=args.file_id, article_id=args.article_id,
                           sha256=args.sha256, locale=config.source_locale, dry_run=args.dry_run)
    except Exception:
        print("Adoption blocked. Check configuration, parsed content, inventory and state.",
              file=sys.stderr)
        return 1
    print(f"Article {args.article_id}: {result}. Parsed Markdown verified. Uploads: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
