import argparse
import sys
from contextlib import ExitStack

from src.config import load_config
from src.indexing.detector import ChangeDetector
from src.indexing.pipeline import SyncPipeline, predict
from src.ingestion.loader import ZendeskLoader
from src.ingestion.transformer import MarkdownTransformer
from src.providers.gemini_store import GeminiVectorStore, chunking_strategy, estimate_chunks
from src.reporting import log_summary, report_payload, write_report
from src.storage.base import StateError
from src.storage.postgres import PostgresStateRepository
from src.storage.sqlite import SQLiteStateRepository


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronize Zendesk articles once.")
    parser.add_argument("--dry-run", action="store_true", help="Save Markdown and predict changes")
    args = parser.parse_args(argv)
    try:
        config = load_config(dry_run=args.dry_run)
    except ValueError:
        print("[ERROR] Check DATABASE_URL, API_KEY, FILE_SEARCH_STORE_NAME, DATA_DIR and SOURCE_LOCALE",
              file=sys.stderr)
        return 1

    store_id = config.file_search_store_name
    database = config.data_dir / "sync.sqlite3"
    loader = ZendeskLoader(config.source_locale)
    transformer = MarkdownTransformer(config.data_dir / "articles")
    strategy = chunking_strategy()
    detector = ChangeDetector(strategy)
    history_failed = False
    print("[INFO] Starting dry-run prediction" if args.dry_run else "[INFO] Starting synchronization")
    print(f"[INFO] Chunking: {strategy['type']}, size={strategy['max_tokens_per_chunk']}, "
          f"overlap={strategy['max_overlap_tokens']}", flush=True)
    try:
        with ExitStack() as stack:
            postgres = None
            state = None
            if config.database_url:
                postgres = stack.enter_context(PostgresStateRepository(
                    config.database_url, store_id, read_only=args.dry_run,
                ))
                if postgres.schema_ready:
                    state = postgres
                else:
                    print("[WARNING] PostgreSQL schema unavailable. No state comparison")
            elif not args.dry_run or (store_id and database.exists()):
                state = stack.enter_context(SQLiteStateRepository(database, read_only=args.dry_run))
            if args.dry_run:
                summary = predict(loader, transformer, detector, state, store_id, estimate_chunks)
            else:
                assert state is not None
                store = stack.enter_context(GeminiVectorStore(
                    config.api_key, store_id, on_progress=state.record_progress,
                ))
                pipeline = SyncPipeline(loader, transformer, detector, state, store)
                if postgres:
                    summary = pipeline.run(reconcile=lambda: store.verify_documents(
                        postgres.active_names(), set(postgres.pending_cleanup(store_id)),
                    ))
                else:
                    summary = pipeline.run()
                payload = report_payload(summary, strategy)
                if postgres:
                    try:
                        postgres.save_report(payload)
                    except StateError:
                        history_failed = True
                        print("[ERROR] Failed to persist sync_runs report", file=sys.stderr)
    except StateError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("[ERROR] Execution failed. Check database, store settings and resource access")
        return 1

    if not args.dry_run:
        try:
            write_report(config.data_dir / "last-run.json", payload)
        except OSError:
            print("[ERROR] Could not save last-run.json")
            return 1
    log_summary(summary)
    return 0 if summary.status == "success" and not history_failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
