import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_dir: Path
    source_locale: str
    api_key: str = field(repr=False)
    file_search_store_name: str = field(repr=False)


def load_config(*, dry_run: bool = False) -> Config:
    key = os.getenv("API_KEY", "").strip()
    store = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
    data_dir = os.getenv("DATA_DIR", "./data").strip()
    locale = os.getenv("SOURCE_LOCALE", "en-us").strip()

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

    return Config(
        data_dir=Path(data_dir),
        source_locale=locale,
        api_key=key,
        file_search_store_name=store,
    )
