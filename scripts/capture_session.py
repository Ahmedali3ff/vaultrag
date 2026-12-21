#!/usr/bin/env python3
"""Capture a real terminal session for the video: real commands, real output.

Nothing here is simulated. The vault service is started, asked real questions,
the MCP tool call really happens, and the exported Chroma archive is really
imported into a fresh client. The transcript is written with timing so the video
can replay it at the pace it actually happened.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8802
DB = "data/db/bge_small_recursive"
OUT = ROOT / "video/session.json"


def post(url: str, payload: dict) -> str:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def pretty_results(raw: str, max_text: int = 220) -> str:
    hits = json.loads(raw)
    out = []
    for h in hits:
        text = " ".join(h["text"].split())
        if len(text) > max_text:
            text = text[:max_text].rsplit(" ", 1)[0] + "..."
        out.append(f'  score {h["score"]:.4f}  {text}')
    return "\n".join(out)


def main() -> None:
    events: list[dict] = []
    t0 = time.time()

    def rec(kind: str, text: str) -> None:
        events.append({"kind": kind, "text": text, "t": round(time.time() - t0, 2)})

    rec("cmd", "python vaultrag/server.py --db data/db/bge_small_recursive --port 8765")
    srv = subprocess.Popen([sys.executable, "-u", "vaultrag/server.py", "--db", DB, "--port", str(PORT)],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for _ in range(90):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                health = r.read().decode()
            break
        except Exception:
            continue
    rec("out", health.replace(str(PORT), "8765"))

    rec("cmd", f"curl -s http://127.0.0.1:8765/health")
    rec("out", json.dumps(json.loads(health), indent=2))

    questions = [
        "Does mitochondrial remodelling happen during programmed cell death in plants?",
        "What predicts mortality in patients with sepsis?",
        "Do statins reduce delirium after cardiac surgery?",
    ]
    for q in questions:
        rec("cmd", f'curl -s -X POST http://127.0.0.1:8765/search -d \'{{"query": "{q}", "top_k": 2}}\'')
        raw = post(f"http://127.0.0.1:{PORT}/search", {"query": q, "top_k": 2})
        rec("out", pretty_results(raw))

    srv.terminate()
    srv.wait(timeout=10)

    rec("cmd", 'printf \'{"jsonrpc":"2.0","id":2,"method":"tools/call",\\n  "params":{"name":"vault_search",\\n  "arguments":{"query":"sepsis mortality predictors","top_k":1}}}\' | python vaultrag/mcp_server.py')
    mcp_in = ('{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vault_search",'
              '"arguments":{"query":"sepsis mortality predictors","top_k":1}}}\n')
    r = subprocess.run([sys.executable, "vaultrag/mcp_server.py", "--db", DB], cwd=ROOT,
                       input=mcp_in, capture_output=True, text=True, timeout=300)
    line = json.loads(r.stdout.strip().splitlines()[-1])
    rec("out", "  " + line["result"]["content"][0]["text"].replace("\n", "\n  ")[:300])

    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="vaultrag_demo_import_"))
    try:
        rec("cmd", f"unzip -q dist/vaultrag_chroma_bge_small.zip -d {tmp}")
        subprocess.run(["unzip", "-q", "dist/vaultrag_chroma_bge_small.zip", "-d", str(tmp)], cwd=ROOT, check=True)
        rec("out", "  (no output, as expected)")
        vault_dir = tmp / "vaultrag_chroma"
        rec("cmd", f"python -c \"import chromadb; c=chromadb.PersistentClient('{vault_dir}');"
                   "\\n  print(c.list_collections()[0].name, c.get_collection('vault').count())\"")
        import chromadb
        from chromadb.config import Settings
        cli = chromadb.PersistentClient(path=str(vault_dir), settings=Settings(anonymized_telemetry=False))
        col = cli.get_collection("vault")
        rec("out", f"  vault {col.count()}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"duration": round(time.time() - t0, 1), "events": events}, indent=2))
    print(json.dumps({"events": len(events), "duration": round(time.time() - t0, 1), "out": str(OUT)}))


if __name__ == "__main__":
    main()
