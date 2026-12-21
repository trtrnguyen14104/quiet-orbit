import json
from collections.abc import Mapping
from typing import Literal

from src.models import Document, SyncRecord


ChangeType = Literal["added", "updated", "skipped"]


class ChangeDetector:
    def __init__(self, strategy: Mapping[str, str | int]) -> None:
        # The local estimator does not affect the remote index.
        settings = {k: v for k, v in strategy.items() if not k.startswith("estimation_")}
        settings["provider"] = "openai"
        self.indexing_signature = json.dumps(settings, sort_keys=True, separators=(",", ":"))

    def detect(self, document: Document, previous: SyncRecord | None) -> ChangeType:
        if previous is None:
            return "added"
        if (document.content_hash == previous.content_hash
                and self.indexing_signature == previous.indexing_signature):
            return "skipped"
        return "updated"
