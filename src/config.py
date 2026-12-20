import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Config:
    data_dir: Path
    source_locale: str
    source_mode: Literal["sections", "all"]
    source_section_ids: tuple[int, ...]
    api_key: str = field(repr=False)
    file_search_store_name: str = field(repr=False)


def _parse_sections(csv: str) -> tuple[int, ...]:
    parts = [part.strip() for part in csv.split(",")]
    if not all(part.isascii() and part.isdecimal() for part in parts):
        raise ValueError("SOURCE_SECTION_IDS")
    try:
        ids = tuple(map(int, parts))
    except ValueError:
        raise ValueError("SOURCE_SECTION_IDS") from None
    if min(ids) <= 0:
        raise ValueError("SOURCE_SECTION_IDS")
    return ids


def load_config(*, dry_run: bool = False) -> Config:
    """Require credentials for sync and allow an optional store for dry runs."""
    key = os.getenv("API_KEY", "").strip()
    store = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
    data_dir = os.getenv("DATA_DIR", "./data").strip()
    locale = os.getenv("SOURCE_LOCALE", "en-us").strip()
    mode = os.getenv("SOURCE_MODE", "sections").strip().lower()
    if mode not in ("sections", "all"):
        raise ValueError("SOURCE_MODE")

    errors = []
    if not dry_run and not key:
        errors.append("API_KEY")
    if (store or not dry_run) and not re.fullmatch(r"fileSearchStores/[A-Za-z0-9_-]+", store):
        errors.append("FILE_SEARCH_STORE_NAME")
    if not data_dir:
        errors.append("DATA_DIR")
    if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*", locale):
        errors.append("SOURCE_LOCALE")
    if errors:
        raise ValueError(", ".join(errors))

    section_ids = ()
    if mode == "sections":
        section_ids = _parse_sections(os.getenv("SOURCE_SECTION_IDS", "26324076807315,26324330971411"))

    return Config(
        data_dir=Path(data_dir),
        source_locale=locale,
        source_mode=mode,
        source_section_ids=section_ids,
        api_key=key,
        file_search_store_name=store,
    )
