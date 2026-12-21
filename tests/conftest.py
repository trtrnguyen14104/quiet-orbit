import pytest


@pytest.fixture(autouse=True)
def isolate_storage(monkeypatch):
    """Never inherit a production connection in offline tests."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
