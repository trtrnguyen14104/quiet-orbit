"""Run from repository root after building quiet-orbit:openai. No production inputs."""

import json
import os
from pathlib import Path
import secrets
import subprocess
from contextlib import ExitStack


IMAGE = "quiet-orbit:openai"
ROOT = Path(__file__).parent
NAME = "quiet-test-" + secrets.token_hex(8)
PASSWORD = secrets.token_hex(24)
URL = f"postgresql://postgres:{PASSWORD}@db/postgres?sslmode=require&channel_binding=require"
STORE = "vs_simulation"


def docker(*args, env=None, script=None, expect=0):
    result = subprocess.run(
        ["docker", *args], text=True, capture_output=True, input=script,
        env={**os.environ, **(env or {})}, timeout=120,
    )
    output = result.stdout + result.stderr
    if PASSWORD in output:
        raise AssertionError("Credential in test output")
    if result.returncode != expect or "Traceback" in result.stderr:
        raise AssertionError(f"Expected exit {expect}, got {result.returncode}: {output}")
    return result.stdout


def application(*args, script=None, expect=0, store=STORE):
    env = dict(RENDER="true", T12_TEST_URL=URL, VECTOR_STORE_ID=store,
               SSL_CERT_FILE="/tls/server.crt")
    if args == ("-m", "src.export_report"):
        env["DATABASE_URL"] = URL
    options = [flag for key in env for flag in ("-e", key)]
    return docker("run", "--rm", "-i", "--network", NAME, "-v", NAME + ":/tls:ro",
                  *options, IMAGE, "python", *args,
                  env=env, script=script, expect=expect)


def run():
    with ExitStack() as cleanup:
        network = docker("network", "create", "--internal", NAME).strip()
        cleanup.callback(docker, "network", "rm", network)
        docker("volume", "create", NAME)
        cleanup.callback(docker, "volume", "rm", NAME)
        # Only the throwaway certificate is mounted. The private key is readable
        # by postgres:16-alpine (uid 70), never by the application (uid 10001).
        docker("run", "--rm", "--network", "none", "-v", NAME + ":/tls", "--user", "0",
               IMAGE, "sh", "-ec", "openssl req -x509 -newkey rsa:2048 -nodes -days 1 "
               "-subj /CN=db -addext subjectAltName=DNS:db -keyout /tls/server.key "
               "-out /tls/server.crt && chmod 600 /tls/server.key && chown 70 /tls/server.key")
        pg = docker("run", "--rm", "-d", "--network", NAME, "--network-alias", "db",
                    "--tmpfs", "/var/lib/postgresql/data", "-v", NAME + ":/tls:ro",
                    "-e", "POSTGRES_PASSWORD", "postgres:16-alpine",
                    "-c", "ssl=on", "-c", "ssl_cert_file=/tls/server.crt",
                    "-c", "ssl_key_file=/tls/server.key", env={"POSTGRES_PASSWORD": PASSWORD}).strip()
        cleanup.callback(docker, "rm", "-f", pg)
        docker("exec", pg, "sh", "-c",
               "until pg_isready -h 127.0.0.1 -U postgres; do sleep 1; done")
        print(application("-", script=(ROOT / "contract.py").read_text()), flush=True)
        cases = {"A": 0, "B": 0, "C": 0, "D": 1, "E": 1, "retry": 0, "F": 1, "G": 0}
        cases.update(J=130, resume=0, lost=1, recover=0, I=1, H=0)
        inventory = [{}, {}]
        for case, code in cases.items():
            if case == "I":
                inventory = [{}, {}]
            store = STORE + "_adopt" if case in ("H", "I") else STORE
            script = (ROOT.parent / "offline_api.py").read_text()
            script += f"\napi = OfflineAPI()\napi.uploads, api.links = {inventory!r}\n"
            script += (ROOT / "scenario.py").read_text()
            output = application("-", case, script=script, expect=code, store=store)
            output, saved = output.split("INVENTORY ", 1)
            inventory = json.loads(saved)
            assert "VERIFIED" in output, output
            if case == "G":
                assert "Predicted Skipped: 30" in output and "Projected chunks (delta): 0" in output
            print(output.split("VERIFIED")[-1].strip(), "exit", code, flush=True)
        report = json.loads(application("-m", "src.export_report"))
        assert report["skipped"] == 29 and report["pending_cleanup"] == 0
    print("Report export and cleanup OK")


if __name__ == "__main__":
    run()
