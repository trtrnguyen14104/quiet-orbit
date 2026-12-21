import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import yaml
from google.genai import types

import main
from src.config import database_options, load_config
from src.providers.gemini_store import GeminiStoreError, GeminiVectorStore
from src.storage.base import StateError

STORE = "fileSearchStores/production"
DOC = STORE + "/documents/one"
URL = "postgresql://user:private-password@ep-direct.neon.tech/db?sslmode=require"


def test_blueprint():
    blueprint = yaml.safe_load(Path("render.yaml").read_text())
    job, = blueprint["services"]
    assert set(blueprint) == {"services"}
    env = job.pop("envVars")
    assert job == dict(type="cron", runtime="docker", name="quiet-orbit-sync",
                       schedule="15 2 * * *", branch="main", autoDeployTrigger="off",
                       plan="0.5c-512mb", region="singapore", dockerfilePath="./Dockerfile",
                       dockerContext=".")
    assert env == [{"key": key, "sync": False}
                   for key in ("API_KEY", "FILE_SEARCH_STORE_NAME", "DATABASE_URL")] + [
        {"key": "DATA_DIR", "value": "/data"}, {"key": "SOURCE_LOCALE", "value": "en-us"},
    ]


@pytest.mark.parametrize("url", [
    "", " ", "sqlite://state", "postgres://", URL.replace("require", "disable"),
    URL.split("?")[0], URL.replace("direct", "direct-pooler"), URL.replace("direct", "direct,node"),
    URL.replace("neon.tech", "neon.tech:65536"), URL.replace("private-password", ""),
    URL + "&options=unsafe", URL.replace("ep-direct.neon.tech", "localhost").split("?")[0],
])
def test_render_must_fail_closed(url, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("API_KEY", "offline")
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", STORE)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "GeminiVectorStore", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="DATABASE_URL"):
        load_config()
    assert main.main([]) == 1
    assert not list(tmp_path.iterdir())
    main.GeminiVectorStore.assert_not_called()
    assert "private-password" not in str(capsys.readouterr())


def test_direct_tls_and_redaction(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    config = load_config(dry_run=True)
    assert "private-password" not in repr(config)
    assert database_options(config.database_url)["sslmode"] == "verify-full"


def test_remote_inventory():
    sdk = Mock()
    store = GeminiVectorStore("offline", STORE, client=sdk)
    listing = sdk.file_search_stores.documents.list
    listing.return_value = []
    store.verify_documents(set(), set())
    with pytest.raises(GeminiStoreError):
        store.verify_documents({DOC}, set())
    listing.return_value = [types.Document(name=DOC, state="STATE_ACTIVE")]
    store.verify_documents({DOC}, set())
    store.verify_documents(set(), {DOC})
    with pytest.raises(GeminiStoreError):
        store.verify_documents(set(), set())
    listing.return_value = [types.Document(name=DOC, state="STATE_PENDING")]
    with pytest.raises(GeminiStoreError):
        store.verify_documents({DOC}, set())
    listing.return_value = [types.Document(name=DOC + "/foreign")]
    with pytest.raises(GeminiStoreError):
        store.verify_documents(set(), set())


@pytest.mark.parametrize("case", ["wrong-store", "orphan", "unresolved", "report", "connect"])
def test_preflight_and_reporting(case, monkeypatch, tmp_path, capsys):
    for key, value in dict(DATA_DIR=str(tmp_path), RENDER="true", DATABASE_URL=URL,
                           API_KEY="private-key", FILE_SEARCH_STORE_NAME=STORE).items():
        monkeypatch.setenv(key, value)
    db = MagicMock()
    state = db.return_value.__enter__.return_value
    state.active_names.return_value = set()
    state.unresolved_uploads.return_value = {1} if case == "unresolved" else set()
    monkeypatch.setattr(main, "PostgresStateRepository", db)
    sdk = Mock()
    stores = sdk.file_search_stores
    stores.get.return_value = types.FileSearchStore(name="wrong" if case == "wrong-store" else STORE)
    stores.documents.list.return_value = [types.Document(name=DOC, state="STATE_ACTIVE")]
    monkeypatch.setattr("src.providers.gemini_store.genai.Client", Mock(return_value=sdk))
    loader = Mock()
    monkeypatch.setattr(main, "ZendeskLoader", loader)
    if case == "report":
        state.save_report.side_effect = StateError(URL)
    elif case == "connect":
        db.side_effect = RuntimeError(URL)
    assert main.main([]) == 1
    output = str(capsys.readouterr())
    if case != "connect":
        report, = state.save_report.call_args.args
        assert report["status"] == "incomplete"
        output += json.dumps(report)
    if case == "report":
        assert "sync_runs" in output
        assert json.loads((tmp_path / "last-run.json").read_bytes()) == report
    if case == "orphan":
        assert "Reconcile" in output
    if case in ("unresolved", "connect"):
        stores.get.assert_not_called()
    assert "private-password" not in output and "private-key" not in output
    loader.return_value.fetch_articles.assert_not_called()
    stores.upload_to_file_search_store.assert_not_called()
    stores.documents.delete.assert_not_called()
