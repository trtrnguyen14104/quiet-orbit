import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import yaml
from offline_api import OfflineAPI

import main
from src.config import database_options, load_config
from src.storage.base import StateError

STORE = "vs_production"
DOC = "file-one"
URL = "postgresql://user:private-password@ep-direct.neon.tech/db?sslmode=require"


def test_blueprint():
    blueprint = yaml.safe_load(Path("render.yaml").read_text())
    job, = blueprint["services"]
    assert set(blueprint) == {"services"}
    env = job.pop("envVars")
    assert job == dict(type="cron", runtime="docker", name="quiet-orbit-sync",
                       schedule="15 14 * * *", branch="main", autoDeployTrigger="off",
                       plan="0.5c-512mb", region="singapore", dockerfilePath="./Dockerfile",
                       dockerContext=".")
    assert env == [{"key": key, "sync": False}
                   for key in ("OPENAI_API_KEY", "VECTOR_STORE_ID", "DATABASE_URL")] + [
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
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("VECTOR_STORE_ID", STORE)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "OpenAIVectorStore", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="DATABASE_URL"):
        load_config()
    assert main.main([]) == 1
    assert not list(tmp_path.iterdir())
    main.OpenAIVectorStore.assert_not_called()
    assert "private-password" not in str(capsys.readouterr())


def test_direct_tls_and_redaction(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    config = load_config(dry_run=True)
    assert "private-password" not in repr(config)
    assert database_options(config.database_url)["sslmode"] == "verify-full"


@pytest.mark.parametrize("case", ["wrong-store", "orphan", "unresolved", "report", "connect"])
def test_preflight_and_reporting(case, monkeypatch, tmp_path, capsys):
    for key, value in dict(DATA_DIR=str(tmp_path), RENDER="true", DATABASE_URL=URL,
                           OPENAI_API_KEY="private-key", VECTOR_STORE_ID=STORE).items():
        monkeypatch.setenv(key, value)
    db = MagicMock()
    state = db.return_value.__enter__.return_value
    state.active_records.return_value = {}
    state.recovery.return_value = {}
    state.unresolved_uploads.return_value = {1} if case == "unresolved" else set()
    monkeypatch.setattr(main, "PostgresStateRepository", db)
    stores = OfflineAPI()
    stores.sid = "vs_wrong" if case == "wrong-store" else STORE
    if case != "unresolved":
        stores.links[DOC] = dict(id=DOC, vector_store_id=STORE, status="completed")
    else:
        state.recovery.return_value = {1: (Mock(remote_document_name=None), "", False)}
    monkeypatch.setattr("src.providers.openai_store.openai.OpenAI", stores.client)
    loader = Mock()
    loader.return_value.fetch_articles.return_value = []
    loader.return_value.unresolved_article_ids = set()
    loader.return_value.rows_without_id = ()
    loader.return_value.invalid_articles = ()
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
    if case == "connect":
        assert not stores.requests
    assert "private-password" not in output and "private-key" not in output
    if case != "unresolved":
        loader.return_value.fetch_articles.assert_not_called()
    assert not stores.calls("POST") and not stores.calls("DELETE")
