"""Optional local regression. Run python -m pytest -s tests/corpus.py with local Markdown articles."""

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from offline_api import OfflineAPI
from src.indexing.chunking import chunking_strategy, estimate_chunks, token_count
from src.indexing.detector import ChangeDetector
from src.indexing.pipeline import SyncPipeline
from src.models import Document
from src.providers.openai_store import OpenAIVectorStore
from src.storage.sqlite import SQLiteStateRepository


def test_corpus(tmp_path):
    docs = {}
    for path in sorted(Path("data/articles").glob("*.md")):
        raw = path.read_bytes()
        text = raw.decode()
        article = int(path.stem)
        url = text.splitlines()[2].removeprefix("Article URL: ")
        docs[article] = Document(article, text, path, url, hashlib.sha256(raw).hexdigest())
    total = sum(estimate_chunks(doc.markdown) for doc in docs.values())
    print("Articles, tokens, chunks:", len(docs), sum(token_count(d.markdown) for d in docs.values()), total)
    api = OfflineAPI()
    assert docs, "No Markdown articles in data/articles"
    source = SimpleNamespace(fetch_articles=lambda: [SimpleNamespace(id=i) for i in docs],
                             invalid_articles=(), rows_without_id=(), unresolved_article_ids=set())
    transformer = SimpleNamespace(transform=lambda row: docs[row.id])
    with SQLiteStateRepository(tmp_path / "simulation.db") as db, api.client() as client:
        store = OpenAIVectorStore("offline", api.sid, client=client, on_progress=db.record_progress)
        pipeline = SyncPipeline(source, transformer, ChangeDetector(chunking_strategy()), db, store)

        def check(added, updated, chunks):
            result = pipeline.run()
            metrics = (result.fetched_unique, result.added, result.updated, result.skipped,
                       result.files_uploaded, result.files_indexed, result.chunks_estimated)
            print("Fetched, added, updated, skipped, uploaded, indexed, estimated:", metrics)
            delta = added + updated
            assert result.status == "success" and not result.failed
            assert metrics == (len(docs), added, updated, len(docs) - delta, delta, delta, chunks)
            assert result.chunks_embedded == (None if delta else 0)
            assert set(api.links) == db.active_records(api.sid).keys()

        check(len(docs), 0, total)
        check(0, 0, 0)
        other = next(iter(docs))
        doc = docs[other]
        raw = (doc.markdown + "\nSynthetic update\n").encode()
        path = tmp_path / doc.path.name
        path.write_bytes(raw)
        docs[other] = replace(doc, markdown=raw.decode(), path=path,
                              content_hash=hashlib.sha256(raw).hexdigest())
        check(0, 1, estimate_chunks(raw.decode()))
