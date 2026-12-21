from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal


ChunkCountMethod = Literal["exact", "unavailable"]


def _require_utc(value: datetime) -> None:
    if value.utcoffset() != timedelta(0):
        raise ValueError("Expected a timezone-aware UTC timestamp")


def _validate_chunk_count(count: int | None, method: ChunkCountMethod) -> None:
    if method == "unavailable" and count is None:
        return
    if method == "exact" and type(count) is int and count >= 0:
        return
    raise ValueError("Invalid chunk count or measurement method")


def _validate_chunk_estimate(estimate: int | None) -> None:
    if estimate is not None and (type(estimate) is not int or estimate < 0):
        raise ValueError("Expected a non-negative integer chunk estimate or None")


@dataclass(frozen=True)
class Article:
    id: int
    title: str
    body_html: str
    source_url: str
    updated_at: datetime

    def __post_init__(self) -> None:
        _require_utc(self.updated_at)


@dataclass(frozen=True)
class Document:
    article_id: int
    markdown: str
    path: Path
    source_url: str
    content_hash: str


@dataclass(frozen=True)
class SyncRecord:
    store_id: str
    article_id: int
    content_hash: str
    remote_document_name: str
    source_url: str
    synced_at: datetime
    indexing_signature: str = ""

    def __post_init__(self) -> None:
        _require_utc(self.synced_at)


@dataclass(frozen=True)
class IndexResult:
    remote_document_name: str
    chunks_embedded: int | None = None
    chunk_count_method: ChunkCountMethod = "unavailable"
    chunks_estimated: int | None = None

    def __post_init__(self) -> None:
        _validate_chunk_count(self.chunks_embedded, self.chunk_count_method)
        _validate_chunk_estimate(self.chunks_estimated)


@dataclass
class RunSummary:
    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    status: str = "running"
    fetched_unique: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    pending_cleanup: int = 0
    files_uploaded: int = 0
    files_indexed: int = 0
    chunks_embedded: int | None = None
    chunk_count_method: ChunkCountMethod = "unavailable"
    duration_seconds: float | None = None
    source_complete: bool = False
    errors: list[str] = field(default_factory=list)
    chunks_estimated: int | None = None
    unresolved_uploads: int = 0
    store_usage_bytes_before: int | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_utc(self.started_at)
        if self.finished_at is not None:
            _require_utc(self.finished_at)
        _validate_chunk_count(self.chunks_embedded, self.chunk_count_method)
        _validate_chunk_estimate(self.chunks_estimated)
