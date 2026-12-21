"""Stateful HTTP transport for the real SDK. Never opens a network connection."""

import json
from email.parser import BytesParser

import httpx2
from openai import OpenAI


class OfflineAPI:
    sid = "vs_test"

    def __init__(self):
        self.uploads = {}
        self.links = {}
        self.requests = []
        self.override = None
        self.status = "completed"
        self.clients = []

    def client(self, **kwargs):
        client = OpenAI(api_key="dummy", base_url="https://offline.invalid/v1",
                               http_client=httpx2.Client(transport=httpx2.MockTransport(self.handle)))
        self.clients.append(client)
        return client

    def calls(self, method, path=""):
        return [p for m, p in self.requests if m == method and p.startswith(path)]

    @property
    def root(self):
        return "/vector_stores/" + self.sid

    def handle(self, req):
        path = req.url.path.removeprefix("/v1")
        self.requests.append((req.method, path))
        if self.override:
            response = self.override(req, path)
            if response is not None:
                return response
        links = self.root + "/files"
        if path == self.root:
            counts = {s: sum(a["status"] == s for a in self.links.values())
                      for s in ("completed", "cancelled", "in_progress", "failed")}
            body = dict(id=self.sid, name="Any display name", status="completed", usage_bytes=123,
                        file_counts=dict(total=len(self.links), **counts))
        elif path == "/files" and req.method == "POST":
            message = BytesParser().parsebytes(
                b"Content-Type: " + req.headers["content-type"].encode() + b"\r\n\r\n" + req.content)
            parts = {p.get_param("name", header="content-disposition"): p for p in message.get_payload()}
            assert parts["purpose"].get_payload() == "user_data"
            assert parts["file"].get_content_type() == "text/markdown"
            raw = parts["file"].get_payload(decode=True)
            fid = f"file-d{len(self.uploads) + 1}"
            body = dict(id=fid, purpose="user_data", bytes=len(raw), status="processed",
                        filename=parts["file"].get_filename())
            self.uploads[fid] = [body, raw.decode("utf-8")]
        elif path.startswith("/files/") and req.method == "GET":
            body = self.uploads[path.split("/")[-1]][0]
        elif path == links and req.method == "POST":
            data = json.loads(req.content)
            fid = data.pop("file_id")
            assert fid in self.uploads and fid not in self.links
            body = self.links[fid] = dict(id=fid, vector_store_id=self.sid, status=self.status, **data)
        elif path == links and req.method == "GET":
            body = dict(object="list", data=list(self.links.values()), has_more=False)
        elif path.startswith(links + "/"):
            fid = path.removeprefix(links + "/").split("/")[0]
            if fid not in self.links:
                return httpx2.Response(404, json={"error": {"message": "missing"}})
            if req.method == "DELETE":
                del self.links[fid]
                body = dict(id=fid, deleted=True)
            elif path.endswith("/content"):
                body = dict(object="list", data=[dict(type="text", text=self.uploads[fid][1])],
                            has_more=False)
            else:
                body = self.links[fid]
        else:
            raise AssertionError("Unexpected endpoint")
        return httpx2.Response(200, json=body)
