from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.models import Article, Document, IndexResult, RunSummary, SyncRecord


ARTICLE_ID = 360051014713
URL = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"
TIME = datetime(2026, 12, 20, 8, tzinfo=UTC)
STORE = "fileSearchStores/test"
REMOTE = f"{STORE}/documents/video"
INVALID_TIMESTAMPS = (
    TIME.replace(tzinfo=None),
    TIME.astimezone(timezone(timedelta(hours=7))),
)


def test_article_preserves_source_data():
    article = Article(
        id=ARTICLE_ID,
        title="How to Use YouTube with OptiSigns",
        body_html="<p>Select <strong>YouTube</strong>.</p>",
        source_url=URL,
        updated_at=TIME,
    )
    assert article.id == ARTICLE_ID
    assert article.title == "How to Use YouTube with OptiSigns"
    assert article.body_html == "<p>Select <strong>YouTube</strong>.</p>"
    assert article.source_url == URL
    assert article.updated_at == TIME


@pytest.mark.parametrize("timestamp", INVALID_TIMESTAMPS)
def test_article_requires_aware_utc(timestamp):
    with pytest.raises(ValueError, match="UTC"):
        Article(ARTICLE_ID, "YouTube", "<p>Video</p>", URL, timestamp)


def test_document_preserves_prepared_content():
    path = Path("data/articles/360051014713.md")
    markdown = f"# YouTube\n\nArticle URL: {URL}\n"
    document = Document(ARTICLE_ID, markdown, path, URL, "hash-v1")

    assert document.article_id == ARTICLE_ID
    assert document.markdown == markdown
    assert document.path == path
    assert document.source_url == URL
    assert document.content_hash == "hash-v1"


def test_sync_record_identifies_the_indexed_version():
    record = SyncRecord(STORE, ARTICLE_ID, "hash-v1", REMOTE, URL, TIME)
    assert (record.store_id, record.article_id) == (STORE, ARTICLE_ID)
    assert record.remote_document_name == REMOTE
    assert record.content_hash == "hash-v1"
    assert record.source_url == URL
    assert record.synced_at == TIME


@pytest.mark.parametrize("timestamp", INVALID_TIMESTAMPS)
def test_sync_record_requires_utc_synced_at(timestamp):
    with pytest.raises(ValueError, match="UTC"):
        SyncRecord(STORE, ARTICLE_ID, "hash-v1", REMOTE, URL, timestamp)


@pytest.mark.parametrize("timestamp", INVALID_TIMESTAMPS)
def test_run_summary_requires_utc_started_at(timestamp):
    with pytest.raises(ValueError, match="UTC"):
        RunSummary("run-1", started_at=timestamp)


@pytest.mark.parametrize("timestamp", INVALID_TIMESTAMPS)
def test_run_summary_requires_utc_finished_at(timestamp):
    with pytest.raises(ValueError, match="UTC"):
        RunSummary("run-1", TIME, finished_at=timestamp)


def test_run_summary_accepts_utc_finished_at():
    end = TIME + timedelta(seconds=5)
    assert RunSummary("run-1", TIME, finished_at=end).finished_at == end


@pytest.mark.parametrize("count", [0, 4])
def test_index_result_preserves_known_count(count):
    result = IndexResult(REMOTE, count, "exact")
    assert result.chunks_embedded == count
    assert result.chunk_count_method == "exact"


def test_index_result_defaults_to_unknown_count():
    result = IndexResult(REMOTE)
    assert result.chunks_embedded is None
    assert result.chunk_count_method == "unavailable"
    assert result.chunks_estimated is None


@pytest.mark.parametrize("estimate", [None, 0, 1, 4, 1000])
def test_estimate_is_independent_of_unknown_exact_count(estimate):
    result = IndexResult(REMOTE, chunks_estimated=estimate)
    summary = RunSummary("run-1", TIME, chunks_estimated=estimate)
    for model in (result, summary):
        assert model.chunks_estimated == estimate
        assert model.chunks_embedded is None
        assert model.chunk_count_method == "unavailable"


@pytest.mark.parametrize("actual", [4, 5])
def test_exact_counts_can_agree_or_disagree_with_estimates(actual):
    result = IndexResult(REMOTE, actual, "exact", chunks_estimated=4)
    summary = RunSummary(
        "run-1", TIME, chunks_embedded=actual, chunk_count_method="exact", chunks_estimated=4,
    )
    for model in (result, summary):
        assert model.chunks_embedded == actual
        assert model.chunk_count_method == "exact"
        assert model.chunks_estimated == 4


@pytest.mark.parametrize("estimate", [-1, 1.5, True, False, "4", []])
def test_index_result_and_summary_reject_invalid_estimates(estimate):
    with pytest.raises(ValueError, match="chunk estimate"):
        IndexResult(REMOTE, chunks_estimated=estimate)
    with pytest.raises(ValueError, match="chunk estimate"):
        RunSummary("run-1", TIME, chunks_estimated=estimate)


@pytest.mark.parametrize(("count", "method"), [
    (0, "unavailable"),
    (None, "exact"),
    (4, "estimated"),
    (4, "estimate"),
    (3, ""),
    (-1, "exact"),
    (1.5, "exact"),
    (True, "exact"),
    (False, "exact"),
])
def test_index_result_and_summary_reject_misleading_counts(count, method):
    with pytest.raises(ValueError):
        IndexResult(REMOTE, count, method)
    with pytest.raises(ValueError):
        RunSummary("run-1", TIME, chunks_embedded=count, chunk_count_method=method)


def test_run_summary_starts_incomplete_with_unknown_chunk_count():
    summary = RunSummary("run-1", TIME)
    assert summary.status == "running"
    assert summary.finished_at is None
    assert summary.duration_seconds is None
    assert not summary.source_complete
    assert summary.fetched_unique == 0
    assert summary.added == summary.updated == summary.skipped == summary.failed == 0
    assert summary.pending_cleanup == 0
    assert summary.files_uploaded == summary.files_indexed == 0
    assert summary.chunks_embedded is None
    assert summary.chunk_count_method == "unavailable"
    assert summary.chunks_estimated is None
    assert summary.errors == []


def test_run_errors_are_isolated():
    first = RunSummary("run-1", TIME)
    second = RunSummary("run-2", TIME)
    first.errors.append("Incomplete source")
    assert second.errors == []


def test_run_without_new_chunks_can_report_zero():
    summary = RunSummary("run-1", TIME, chunks_embedded=0, chunk_count_method="exact")
    assert summary.chunks_embedded == 0


@pytest.mark.parametrize(("model", "attribute"), [
    (Article(ARTICLE_ID, "YouTube", "<p>Video</p>", URL, TIME), "source_url"),
    (Document(ARTICLE_ID, "# YouTube", Path("video.md"), URL, "hash-v1"), "content_hash"),
    (SyncRecord(STORE, ARTICLE_ID, "hash-v1", REMOTE, URL, TIME), "store_id"),
    (IndexResult(REMOTE), "remote_document_name"),
])
def test_indexing_inputs_and_results_are_immutable(model, attribute):
    with pytest.raises(FrozenInstanceError):
        setattr(model, attribute, "changed")
