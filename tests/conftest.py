import pytest


@pytest.fixture(autouse=True)
def isolate_storage(monkeypatch):
    """Never inherit a production connection in offline tests."""
    for key in ("OPENAI_API_KEY", "API_KEY", "VECTOR_STORE_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
