"""MCP connector for Yankee AI: the agent decides when to query the vault.

Yankee AI registers custom stdio MCP servers, so this exposes one tool,
`vault_search`, over JSON-RPC 2.0 on stdin/stdout. Register it in
Settings -> Connectors -> + Custom with the command below and the agent can pull
private evidence mid-conversation, on its own judgement, without any data
leaving the machine.

    python vaultrag/mcp_server.py --db data/db/bge_small_recursive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag.server import Vault  # noqa: E402

TOOL = {
    "name": "vault_search",
    "description": (
        "Search the user's private local document vault. Use when the question needs "
        "evidence from the user's own documents rather than general knowledge. "
        "Returns the most relevant passages with similarity scores."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "what to look for, in natural language"},
            "top_k": {"type": "integer", "description": "how many passages to return (default 5)", "default": 5},
        },
        "required": ["query"],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/db/bge_small_recursive")
    ap.add_argument("--model", default="bge_small")
    ap.add_argument("--key", default="")
    ap.add_argument("--rotate", action="store_true")
    args = ap.parse_args()

    vault = Vault(args.db, args.model, args.key, args.rotate)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, mid = msg.get("method"), msg.get("id")

        if method == "initialize":
            result = {
                "protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vaultrag", "version": "0.1.0"},
            }
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            params = msg.get("params", {})
            if params.get("name") != "vault_search":
                result = {"content": [{"type": "text", "text": f"unknown tool {params.get('name')}"}], "isError": True}
            else:
                a = params.get("arguments", {})
                hits = vault.search(a.get("query", ""), int(a.get("top_k", 5)))
                text = "\n\n".join(f"[{i+1}] score={h['score']:.3f}\n{h['text']}" for i, h in enumerate(hits))
                result = {"content": [{"type": "text", "text": text or "no results"}]}
        elif method and method.startswith("notifications/"):
            continue
        else:
            result = {}

        if mid is not None:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
