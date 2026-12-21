import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.indexing.pipeline import Prediction
from src.models import RunSummary


def report_payload(summary: RunSummary, strategy: dict[str, str | int]) -> dict:
    payload = asdict(summary)
    payload["chunking_strategy"] = strategy
    payload["started_at"] = summary.started_at.isoformat()
    payload["finished_at"] = summary.finished_at.isoformat() if summary.finished_at else None
    return payload


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
    ) as temp:
        json.dump(payload, temp, indent=2)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
        temp.close()
        Path(temp.name).replace(path)


def log_summary(summary: RunSummary) -> None:
    preview = isinstance(summary, Prediction)
    label = "Dry-run prediction" if preview else "Synchronization"
    if not preview:
        print(f"[INFO] Run ID: {summary.run_id}")
    print(f"[INFO] Source articles fetched (unique IDs): {summary.fetched_unique}")
    if isinstance(summary, Prediction) and not summary.comparison_available:
        print("[INFO] Comparison unavailable without a target store and existing state")
    else:
        prefix = "Predicted " if preview else ""
        for key in ("added", "updated", "skipped"):
            print(f"[INFO] {prefix}{key.capitalize()}: {getattr(summary, key)}")
    print(f"[INFO] Failed: {summary.failed}")
    if isinstance(summary, Prediction):
        scope = "delta" if summary.comparison_available else "all transformed articles"
        print(f"[INFO] Projected chunks ({scope}): {summary.projected_chunks}")
    else:
        print(f"[INFO] Files uploaded: {summary.files_uploaded}")
        print(f"[INFO] Files indexed: {summary.files_indexed}")
        estimate = summary.chunks_estimated
        print(f"[INFO] Estimated chunks: {estimate if estimate is not None else 'unavailable'}")
        if summary.chunks_embedded is not None:
            print(f"[INFO] Embedded chunks: {summary.chunks_embedded}")
        print(f"[INFO] Unresolved uploads: {summary.unresolved_uploads}")
        print(f"[INFO] Pending cleanup: {summary.pending_cleanup}")
    for warning in summary.warnings:
        print(f"[WARNING] {warning}")
    for error in summary.errors[:5]:
        print(f"[ERROR] {error}")
    if len(summary.errors) > 5:
        print(f"[ERROR] Additional errors: {len(summary.errors) - 5}")
    print(f"[INFO] Duration: {summary.duration_seconds:.2f}s")
    print(f"[INFO] {label}: {summary.status}")
