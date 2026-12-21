from pathlib import Path

import pytest

from src.config import load_config


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    for name in (
        "OPENAI_API_KEY", "VECTOR_STORE_ID", "DATA_DIR",
        "SOURCE_LOCALE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_dry_run_defaults():
    config = load_config(dry_run=True)
    assert config.data_dir == Path("./data")
    assert config.source_locale == "en-us"
    assert not config.api_key
    assert not config.vector_store_id


def test_sync_overrides_and_redaction(monkeypatch, caplog, capsys):
    key = "dummy-test-value"
    store = "vs_test-123"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("VECTOR_STORE_ID", store)
    monkeypatch.setenv("DATA_DIR", "./custom")
    monkeypatch.setenv("SOURCE_LOCALE", "fr-ca")
    config = load_config()
    assert config.data_dir == Path("custom")
    assert config.source_locale == "fr-ca"
    assert config.api_key == key
    assert config.vector_store_id == store

    monkeypatch.setenv("VECTOR_STORE_ID", key)
    with pytest.raises(ValueError) as error:
        load_config()
    output = repr(config) + str(error.value) + caplog.text + repr(capsys.readouterr())
    assert key not in output
    assert store not in output


def test_missing_sync_settings():
    with pytest.raises(ValueError, match="^OPENAI_API_KEY, VECTOR_STORE_ID$"):
        load_config()


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "VECTOR_STORE_ID"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_sync_requires_each_setting(monkeypatch, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-value")
    monkeypatch.setenv("VECTOR_STORE_ID", "vs_test")
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name}$"):
        load_config()


@pytest.mark.parametrize("store", [
    "test", "vs_", "vs_a b",
    "vs_a/documents/b", "vs_..",
])
def test_invalid_store(monkeypatch, store):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-test-value")
    monkeypatch.setenv("VECTOR_STORE_ID", store)
    with pytest.raises(ValueError, match="^VECTOR_STORE_ID$"):
        load_config()


@pytest.mark.parametrize(("name", "value"), [
    ("DATA_DIR", " "), ("SOURCE_LOCALE", ""), ("SOURCE_LOCALE", "../en-us"),
])
def test_invalid_source_settings(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name}$"):
        load_config(dry_run=True)


def test_runtime_key_fallback(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_ID", "vs_test")
    monkeypatch.setenv("API_KEY", "AIza-obsolete")
    with pytest.raises(ValueError):
        load_config()
    monkeypatch.setenv("API_KEY", "sk-offline")
    assert load_config().api_key == "sk-offline"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-canonical")
    assert load_config().api_key == "sk-canonical"
