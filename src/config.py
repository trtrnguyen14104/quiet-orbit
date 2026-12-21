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
    database_url: str = field(default="", repr=False)


def database_options(url: str) -> dict[str, str]:
    """Allow a single direct PostgreSQL endpoint. Only development loopback may omit TLS."""
    from psycopg import ProgrammingError
    from psycopg.conninfo import conninfo_to_dict

    try:
        options = conninfo_to_dict(url)
    except (ProgrammingError, ValueError):
        raise ValueError("DATABASE_URL") from None
    host = options.get("host", "").lower()
    local = host in {"localhost", "127.0.0.1", "::1"} and not os.getenv("RENDER")
    if (not url.startswith(("postgresql://", "postgres://"))
            or not host or "," in host or "-pooler" in host or "/" in host
            or not all(options.get(k) for k in ("dbname", "user", "password"))
            or options.keys() - {"host", "port", "dbname", "user", "password",
                                 "sslmode", "channel_binding"}
            or not 0 < int(options.get("port", "5432")) <= 65535):
        raise ValueError("DATABASE_URL")
    if not local:
        if options.get("sslmode") not in {"require", "verify-full"}:
            raise ValueError("DATABASE_URL")
        options.update(sslmode="verify-full", sslrootcert="system")
    return options


def load_config(*, dry_run: bool = False) -> Config:
    key = os.getenv("API_KEY", "").strip()
    store = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
    data_dir = os.getenv("DATA_DIR", "./data").strip()
    locale = os.getenv("SOURCE_LOCALE", "en-us").strip()

    errors = []
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        try:
            database_options(url)
        except ValueError:
            errors.append("DATABASE_URL")
    elif os.getenv("RENDER"):
        errors.append("DATABASE_URL")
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
        database_url=url,
    )
