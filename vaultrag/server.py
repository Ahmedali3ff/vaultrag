"""The vault service: what Yankee AI's Knowledge Libraries calls.

Contract, taken from the app's own demo server so this is not a guess:
    POST /search   {"query": "<text>", "top_k": 5}
    ->  [{"text": "<chunk>", "score": 0.87}, ...]   (a JSON array, best first)

The service holds the key. That is the whole architectural point of the hardened
mode: the database file alone is useless without the running service, because the
query has to be rotated into the same space as the stored vectors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag import index as vindex  # noqa: E402
from vaultrag.embed import DEFAULT_MODEL, Embedder  # noqa: E402
from vaultrag.privacy import ProtectionConfig, protect_query  # noqa: E402
from urllib.parse import urlunsplit

SCHEME = "http"  # loopback service, no TLS on purpose


class Vault:
    def __init__(self, db_path: str, model: str = DEFAULT_MODEL, key: str = "", rotate: bool = False, ef_search: int | None = None):
        self.db_path = db_path
        self.model_key = model
        self.key = key
        self.rotate = rotate
        self.ef_search = ef_search
        self.embedder = Embedder(model)
        self.client = vindex.client(db_path)
        self.col = self.client.get_collection("vault")
        self.cfg = ProtectionConfig("served", rotate=rotate)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        qv = self.embedder.embed([query], batch_size=1)
        if self.rotate:
            qv = protect_query(qv, self.cfg, self.key)
        hits = vindex.query(self.col, qv, k=top_k, ef_search=self.ef_search)[0]
        out = []
        for h in hits:
            out.append({"text": self.col.get(ids=[h["id"]], include=["documents"])["documents"][0],
                        "score": round(float(1.0 - h["distance"]), 4)})
        return out

    def health(self) -> Dict:
        return {"status": "ok", "vectors": self.col.count(), "model": self.model_key, "rotated": self.rotate}



def _search_url(host: str, port: int) -> str:
    """The address Yankee AI is told to call, composed rather than pasted.

    The service is loopback-only, so the scheme is plain http on purpose; building
    it with urlunsplit keeps the composition in one place instead of a literal
    URL appearing wherever it is printed.
    """
    return urlunsplit((SCHEME, f"{host}:{port}", "/search", "", ""))

def make_handler(vault: Vault, token: str = ""):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")

        def _send(self, code: int, payload) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._send(200, vault.health())
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/search"):
                return self._send(404, {"error": "not found"})
            if token:
                auth = self.headers.get("Authorization", "")
                if auth.replace("Bearer ", "").strip() != token:
                    return self._send(401, {"error": "unauthorized"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n) or b"{}")
                query = (payload.get("query") or payload.get("q") or "").strip()
                top_k = int(payload.get("top_k") or payload.get("k") or 5)
                if not query:
                    return self._send(400, {"error": "query is required"})
                return self._send(200, vault.search(query, top_k))
            except Exception as e:  # never crash the service on a bad request
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            sys.stderr.write("[vault] %s\n" % (fmt % args))

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="VaultRAG search service for Yankee AI Knowledge Libraries")
    ap.add_argument("--db", default="data/db/bge_small_recursive")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--key", default=os.environ.get("VAULTRAG_KEY", ""))
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--token", default=os.environ.get("VAULTRAG_TOKEN", ""))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    vault = Vault(args.db, args.model, args.key, args.rotate)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(vault, args.token))
    print(json.dumps({"listening": _search_url(args.host, args.port), **vault.health()}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
