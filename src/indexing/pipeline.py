from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from uuid import uuid4

from src.indexing.detector import ChangeDetector
from src.ingestion.loader import InsufficientArticles, ZendeskLoader
from src.ingestion.transformer import MarkdownTransformer
from src.models import Article, Document, IndexResult, RunSummary, SyncRecord
from src.providers.base import UploadProgress, VectorStore, VectorStoreError, check_file_id, validate_document
from src.storage.base import STATE_ERRORS, StateRepository


def _status(error: VectorStoreError) -> str:
    code = error.http_status
    return f" (HTTP {code})" if type(code) is int and 100 <= code <= 599 else ""


def _fetch(loader: ZendeskLoader, summary: RunSummary) -> list[Article]:
    try:
        rows = loader.fetch_articles()
    except InsufficientArticles as exc:
        summary.errors.append(f"Source has too few valid articles ({exc.count})")
        summary.fetched_unique = exc.count
        rows = []
    except Exception:
        summary.errors.append("Source retrieval incomplete")
        return []
    else:
        summary.source_complete = True

    articles: dict[int, Article] = {}
    for row in rows:
        if row.id not in articles or row.updated_at > articles[row.id].updated_at:
            articles[row.id] = row
    unresolved = loader.unresolved_article_ids - articles.keys()
    summary.fetched_unique += len(articles) + len(unresolved)
    summary.failed = len(unresolved)
    for article_id in sorted(unresolved):
        summary.errors.append(f"Article {article_id}: invalid source data")
    if loader.rows_without_id:
        summary.errors.append(f"Source rows without an ID: {len(loader.rows_without_id)}")
    if loader.invalid_articles:
        rejected = len(loader.invalid_articles)
        summary.warnings.append(f"Rejected source rows (including duplicates): {rejected}")
    return list(articles.values())


def _documents(articles: list[Article], transformer: MarkdownTransformer,
               summary: RunSummary) -> Iterator[Document]:
    for number, article in enumerate(articles, 1):
        if number % 25 == 0:
            print(f"[INFO] Processing article {number} of {len(articles)}", flush=True)
        try:
            document = transformer.transform(article)
        except Exception:
            summary.failed += 1
            summary.errors.append(f"Article {article.id}: Markdown transformation failed")
            continue
        yield document


def _finish(summary: RunSummary, start: float) -> None:
    summary.finished_at = datetime.now(UTC)
    summary.duration_seconds = round(monotonic() - start, 3)
    complete = summary.source_complete and not (
        summary.errors or summary.failed or summary.pending_cleanup
    )
    summary.status = "success" if complete else "incomplete"


def _count_indexed(summary: RunSummary, result: IndexResult) -> None:
    summary.files_indexed += 1
    if result.chunks_embedded is None:
        summary.chunks_embedded = None
        summary.chunk_count_method = "unavailable"
    elif summary.chunks_embedded is not None:
        summary.chunks_embedded += result.chunks_embedded
    if result.chunks_estimated is None:
        summary.chunks_estimated = None
    elif summary.chunks_estimated is not None:
        summary.chunks_estimated += result.chunks_estimated


class SyncPipeline:
    def __init__(
        self, loader: ZendeskLoader, transformer: MarkdownTransformer, detector: ChangeDetector,
        repository: StateRepository, vector_store: VectorStore,
    ) -> None:
        self.loader = loader
        self.transformer = transformer
        self.detector = detector
        self.repository = repository
        self.store = vector_store

    def run(self) -> RunSummary:
        start = monotonic()
        summary = RunSummary(str(uuid4()), datetime.now(UTC))
        store_id = self.store.store_id
        try:
            self._sync(summary)
        except (*STATE_ERRORS, OverflowError, ValueError):
            summary.errors.append("State failure. Check database and upload_recovery")
        try:
            summary.pending_cleanup = len(self.repository.pending_cleanup(store_id))
            blocked = self.repository.unresolved_uploads(store_id)
            summary.unresolved_uploads = len(blocked)
            if blocked:
                summary.errors.append(
                    f"{len(blocked)} unresolved upload(s). Inspect upload_recovery in the database "
                    "and reconcile with the store before retrying."
                )
            if blocked and self.repository.has_uncertain_uploads(store_id):
                summary.chunks_embedded = None
                summary.chunk_count_method = "unavailable"
                if not summary.files_indexed:
                    summary.chunks_estimated = None
        except STATE_ERRORS:
            summary.errors.append("Could not read pending cleanup or upload state")
        if summary.chunks_embedded is None:
            summary.warnings.append("Exact embedded chunk count unavailable")
        _finish(summary, start)
        return summary

    def _sync(self, summary: RunSummary) -> None:
        store_id = self.store.store_id
        recovery = self.repository.recovery(store_id)
        recovering = {progress.remote_document_name for progress, _, _ in recovery.values()
                      if progress.remote_document_name}
        active = self.repository.active_records(store_id)
        pending = self.repository.pending_cleanup(store_id)
        try:
            summary.store_usage_bytes_before = self.store.verify_documents(
                active, set(pending), recovering,
            )
        except VectorStoreError as exc:
            summary.errors.append("Reconcile OpenAI store access and inventory with database state"
                                  + _status(exc))
            return
        articles = _fetch(self.loader, summary)
        if not summary.source_complete:
            return
        for name in pending:
            if not self._cleanup(name, summary):
                return

        summary.chunks_embedded = summary.chunks_estimated = 0
        summary.chunk_count_method = "exact"
        by_article = {r.article_id: r for r in active.values()}
        for document in _documents(articles, self.transformer, summary):
            article_id = document.article_id
            resume, signature, indexed = recovery.get(article_id, (None, "", False))
            if resume and (not resume.remote_document_name
                           or resume.content_hash != document.content_hash
                           or signature != self.detector.indexing_signature):
                summary.failed += 1
                summary.errors.append(f"Article {article_id}: upload requires reconciliation")
                continue
            previous = by_article.get(article_id)
            change = self.detector.detect(document, previous)
            if change == "skipped":
                summary.skipped += 1
                continue

            try:
                record = self._index(document, summary, resume, indexed)
            except VectorStoreError as exc:
                summary.failed += 1
                summary.errors.append(f"Article {article_id}: upload or indexing failed{_status(exc)}")
                if exc.global_failure:
                    summary.errors.append("Provider or progress write failure. Stopped early")
                    return
                continue
            except (*STATE_ERRORS, ValueError):
                summary.failed += 1
                summary.errors.append(f"Article {article_id}: failed to persist upload state")
                raise

            if change == "added":
                summary.added += 1
            else:
                summary.updated += 1
            if previous and previous.remote_document_name != record.remote_document_name:
                if not self._cleanup(previous.remote_document_name, summary):
                    return

    def _index(self, document: Document, summary: RunSummary,
               resume: UploadProgress | None, indexed: bool) -> SyncRecord:
        store_id = self.store.store_id
        signature = self.detector.indexing_signature
        try:
            validate_document(document)
        except (OSError, ValueError):
            raise VectorStoreError("Invalid local document") from None
        if not resume:
            self.repository.begin_upload(store_id, document, signature)
        try:
            result = (self.store.upload_and_wait(document, resume=resume) if resume
                      else self.store.upload_and_wait(document))
        except VectorStoreError as exc:
            progress = exc.progress
            if progress and (progress.store_id, progress.article_id, progress.content_hash) != (
                store_id, document.article_id, document.content_hash
            ):
                raise
            name = progress.remote_document_name if progress else None
            if name:
                # A returned document confirms upload even if indexing later fails.
                check_file_id(name)
                if not resume:
                    summary.files_uploaded += 1
            if exc.upload_uncertain:
                if progress:
                    self.repository.record_progress(progress)
            else:
                self.repository.confirm_failure(store_id, document.article_id, name)
            raise
        except Exception:
            # Keep the durable reservation and stop on unexpected failures.
            error = VectorStoreError("Unconfirmed upload")
            error.global_failure = True
            raise error from None

        try:
            check_file_id(result.remote_document_name)
            if resume and resume.remote_document_name != result.remote_document_name:
                raise ValueError
        except ValueError:
            raise VectorStoreError("Invalid document identity") from None
        if not resume:
            summary.files_uploaded += 1
        if not indexed:
            _count_indexed(summary, result)
        record = SyncRecord(
            store_id, document.article_id, document.content_hash, result.remote_document_name,
            document.source_url, datetime.now(UTC), signature,
        )
        # Persist evidence separately so a failed activation cannot roll it back.
        self.repository.record_progress(
            UploadProgress(store_id, document.article_id, document.content_hash,
                           remote_document_name=result.remote_document_name),
            indexed_at=record.synced_at,
        )
        self.repository.activate(record)
        return record

    def _cleanup(self, name: str, summary: RunSummary) -> bool:
        """Return false only if a global failure prevents further work."""
        store_id = self.store.store_id
        try:
            if not self.repository.can_delete(store_id, name):
                summary.errors.append("Refused cleanup of a protected document")
                return True
            self.store.delete_document(name)
        except STATE_ERRORS:
            raise
        except Exception as exc:
            status = _status(exc) if isinstance(exc, VectorStoreError) else ""
            summary.errors.append(f"Document cleanup failed{status}. Retained for the next run")
            return not (isinstance(exc, VectorStoreError) and exc.global_failure)
        self.repository.acknowledge_cleanup(store_id, name)
        return True


@dataclass
class Prediction(RunSummary):
    projected_chunks: int = 0
    comparison_available: bool = False


def predict(
    loader: ZendeskLoader, transformer: MarkdownTransformer, detector: ChangeDetector,
    repository: StateRepository | None, store_id: str, estimate: Callable[[str], int],
) -> Prediction:
    """Transform locally. No vector store or write operations are needed."""
    start = monotonic()
    summary = Prediction(str(uuid4()), datetime.now(UTC))
    articles = _fetch(loader, summary)
    summary.comparison_available = bool(store_id and repository)
    blocked = set()
    by_article = {}
    if repository and store_id and articles:
        blocked = repository.unresolved_uploads(store_id)
        by_article = {r.article_id: r for r in repository.active_records(store_id).values()}
    if blocked:
        summary.errors.append(f"{len(blocked)} upload(s) require reconciliation")
    for document in _documents(articles, transformer, summary):
        if summary.comparison_available:
            if document.article_id in blocked:
                summary.failed += 1
                continue
            change = detector.detect(document, by_article.get(document.article_id))
            if change == "skipped":
                summary.skipped += 1
                continue
            if change == "added":
                summary.added += 1
            else:
                summary.updated += 1
        summary.projected_chunks += estimate(document.markdown)
    _finish(summary, start)
    return summary
