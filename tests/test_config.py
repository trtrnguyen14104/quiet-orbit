from pathlib import Path

import pytest

from src.config import load_config


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    for name in (
        "API_KEY", "FILE_SEARCH_STORE_NAME", "DATA_DIR",
        "SOURCE_LOCALE", "SOURCE_MODE", "SOURCE_SECTION_IDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_dry_run_defaults():
    config = load_config(dry_run=True)
    assert config.data_dir == Path("./data")
    assert config.source_locale == "en-us"
    assert config.source_mode == "sections"
    assert config.source_section_ids == (26324076807315, 26324330971411)
    assert not config.api_key
    assert not config.file_search_store_name


def test_sync_overrides_and_redaction(monkeypatch, caplog, capsys):
    key = "dummy-test-value"
    store = "fileSearchStores/test-123"
    monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", store)
    monkeypatch.setenv("DATA_DIR", "./custom")
    monkeypatch.setenv("SOURCE_LOCALE", "fr-ca")
    monkeypatch.setenv("SOURCE_MODE", "sections")
    monkeypatch.setenv("SOURCE_SECTION_IDS", " 42, 7 ")
    config = load_config()
    assert config.data_dir == Path("custom")
    assert config.source_locale == "fr-ca"
    assert config.source_section_ids == (42, 7)
    assert config.api_key == key
    assert config.file_search_store_name == store

    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", key)
    with pytest.raises(ValueError) as error:
        load_config()
    output = repr(config) + str(error.value) + caplog.text + repr(capsys.readouterr())
    assert key not in output
    assert store not in output


@pytest.mark.parametrize("value", ["", " ", "0", "1,-2", "1,,2", ",1", "1,", "2.5", "a", "+2", "1_0"])
def test_invalid_sections(monkeypatch, value):
    monkeypatch.setenv("SOURCE_SECTION_IDS", value)
    with pytest.raises(ValueError, match="^SOURCE_SECTION_IDS$"):
        load_config(dry_run=True)


@pytest.mark.parametrize("sections", [None, "", "42,7", "invalid"])
def test_all_ignores_section_filter(monkeypatch, sections):
    monkeypatch.setenv("SOURCE_MODE", "all")
    if sections is not None:
        monkeypatch.setenv("SOURCE_SECTION_IDS", sections)
    config = load_config(dry_run=True)
    assert config.source_mode == "all"
    assert config.source_section_ids == ()


def test_all_sync_requires_credentials(monkeypatch):
    monkeypatch.setenv("SOURCE_MODE", " ALL ")
    with pytest.raises(ValueError, match="^API_KEY, FILE_SEARCH_STORE_NAME$"):
        load_config()
    monkeypatch.setenv("API_KEY", "dummy-test-value")
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", "fileSearchStores/test")
    assert load_config().source_mode == "all"


@pytest.mark.parametrize("mode", ["", "  ", "section", "*"])
def test_invalid_source_mode(monkeypatch, mode):
    monkeypatch.setenv("SOURCE_MODE", mode)
    with pytest.raises(ValueError, match="^SOURCE_MODE$"):
        load_config(dry_run=True)


def test_missing_sync_settings():
    with pytest.raises(ValueError, match="^API_KEY, FILE_SEARCH_STORE_NAME$"):
        load_config()


@pytest.mark.parametrize("name", ["API_KEY", "FILE_SEARCH_STORE_NAME"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_sync_requires_each_setting(monkeypatch, name, value):
    monkeypatch.setenv("API_KEY", "dummy-test-value")
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", "fileSearchStores/test")
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name}$"):
        load_config()


@pytest.mark.parametrize("store", [
    "test", "fileSearchStores/", "fileSearchStores/a b",
    "fileSearchStores/a/documents/b", "fileSearchStores/..",
])
def test_invalid_store(monkeypatch, store):
    monkeypatch.setenv("API_KEY", "dummy-test-value")
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", store)
    with pytest.raises(ValueError, match="^FILE_SEARCH_STORE_NAME$"):
        load_config()


@pytest.mark.parametrize(("name", "value"), [
    ("DATA_DIR", " "), ("SOURCE_LOCALE", ""), ("SOURCE_LOCALE", "../en-us"),
])
def test_invalid_source_settings(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name}$"):
        load_config(dry_run=True)
