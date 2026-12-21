from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from src.indexing.detector import ChangeDetector
from src.ingestion.transformer import MarkdownTransformer
from src.models import Article, SyncRecord
from src.indexing.chunking import chunking_strategy


def test_only_final_markdown_and_index_settings_affect_change(tmp_path):
    article = Article(1, "Title", "<p>Body</p>", "https://example.org", datetime.now(UTC))
    transformer = MarkdownTransformer(tmp_path)
    detector = ChangeDetector(chunking_strategy())
    doc = transformer.transform(article)
    assert detector.detect(doc, None) == "added"
    previous = SyncRecord("store", 1, doc.content_hash, "name", doc.source_url,
                          article.updated_at, detector.indexing_signature)
    assert detector.detect(doc, previous) == "skipped"
    newer = transformer.transform(replace(article, updated_at=article.updated_at + timedelta(days=1)))
    assert detector.detect(newer, previous) == "skipped"
    changed = transformer.transform(replace(article, body_html="Other"))
    assert detector.detect(changed, previous) == "updated"
    assert detector.detect(doc, previous) == "skipped"


@pytest.mark.parametrize("field", ["type", "max_chunk_size_tokens", "chunk_overlap_tokens"])
def test_signature_is_stable_and_covers_index_settings(field):
    strategy = chunking_strategy()
    signature = ChangeDetector(strategy).indexing_signature
    assert signature == ChangeDetector(dict(reversed(strategy.items()))).indexing_signature
    assert signature == ChangeDetector(strategy | {"estimation_method": "new"}).indexing_signature
    assert signature == ChangeDetector(strategy | {"estimation_encoding": "other"}).indexing_signature
    assert signature != ChangeDetector(strategy | {field: "changed"}).indexing_signature
