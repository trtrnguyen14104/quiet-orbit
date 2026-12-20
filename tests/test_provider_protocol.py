import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.models import Article, Document, IndexResult, SyncRecord
from src.providers.base import VectorStore


class FakeVectorStore:
    def __init__(self) -> None:
        self.uploads: list[Document] = []
        self.deletions: list[str] = []

    @property
    def store_id(self) -> str:
        return "fileSearchStores/test"

    def upload_and_wait(self, document: Document) -> IndexResult:
        self.uploads.append(document)
        return IndexResult(f"{self.store_id}/documents/new")

    def delete_document(self, document_name: str) -> None:
        self.deletions.append(document_name)


def test_article_to_sync_record_with_structural_provider():
    fake = FakeVectorStore()
    store: VectorStore = fake
    article = Article(
        id=360051014713,
        title="How to Use YouTube with OptiSigns",
        body_html="<p>Select YouTube.</p>",
        source_url=(
            "https://support.optisigns.com/hc/en-us/articles/"
            "360051014713-How-to-Use-YouTube-with-OptiSigns"
        ),
        updated_at=datetime(2026, 12, 19, tzinfo=UTC),
    )
    document = Document(
        article_id=article.id,
        markdown=f"# {article.title}\n\nArticle URL: {article.source_url}\n\nSelect YouTube.\n",
        path=Path("data/articles") / f"{article.id}.md",
        source_url=article.source_url,
        content_hash="hash-v2",
    )

    result = store.upload_and_wait(document)
    assert fake.uploads == [document]
    assert isinstance(result, IndexResult)
    assert result.chunks_embedded is None

    record = SyncRecord(
        store_id=store.store_id,
        article_id=document.article_id,
        content_hash=document.content_hash,
        remote_document_name=result.remote_document_name,
        source_url=document.source_url,
        synced_at=datetime(2026, 12, 20, tzinfo=UTC),
    )
    assert (record.store_id, record.article_id) == ("fileSearchStores/test", article.id)
    assert record.remote_document_name == "fileSearchStores/test/documents/new"
    assert record.content_hash == "hash-v2"
    assert record.source_url == article.source_url


def test_delete_targets_only_the_requested_document():
    fake = FakeVectorStore()
    store: VectorStore = fake
    old_name = f"{store.store_id}/documents/old"
    store.delete_document(old_name)
    assert fake.deletions == [old_name]


def test_imports_without_credentials_network_or_site_packages():
    script = """
import os
import sys

os.environ.clear()
sys.modules["socket"] = None
from src.models import Article, Document, IndexResult, RunSummary, SyncRecord
from src.providers.base import VectorStore
assert "src.config" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-E", "-S", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
