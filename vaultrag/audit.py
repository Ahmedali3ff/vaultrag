"""Network egress audit.

The first privacy property is the one that needs no threat model: during ingest
and query, nothing leaves the machine. We do not assert it, we record it, by
installing an audit hook that sees every socket connect, DNS lookup and URL open
in the process, then reporting the list. A positive control proves the instrument
can actually catch an outbound call, so a clean run means something.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List

_WATCHED = {
    "socket.connect": "connect",
    "socket.getaddrinfo": "dns",
    "socket.gethostbyname": "dns",
    "urllib.Request": "http",
}


class EgressAudit:
    def __init__(self) -> None:
        self.events: List[Dict] = []
        self._installed = False

    def _hook(self, event: str, args) -> None:
        kind = _WATCHED.get(event)
        if kind is None:
            return
        detail = ""
        try:
            if kind == "connect" and len(args) >= 2 and isinstance(args[1], tuple):
                detail = f"{args[1][0]}:{args[1][1]}"
            elif kind == "dns":
                detail = str(args[0])
            elif kind == "http":
                detail = str(args[0])[:200]
        except Exception:
            pass
        if _is_local(detail):
            return
        self.events.append({"event": event, "detail": detail, "t": round(time.time(), 3)})

    def install(self) -> "EgressAudit":
        if not self._installed:
            sys.addaudithook(self._hook)
            self._installed = True
        return self

    @property
    def count(self) -> int:
        return len(self.events)

    def report(self, label: str) -> Dict:
        return {
            "label": label,
            "external_connections": self.count,
            "events": self.events[:50],
            "clean": self.count == 0,
            "instrument": "sys.addaudithook: socket.connect, socket.getaddrinfo, urllib.Request",
        }


def _is_local(detail: str) -> bool:
    if not detail:
        return True
    tmp = tempfile.gettempdir().rstrip("/") + "/"
    for prefix in ("127.", "localhost", "::1", "0.0.0.0", tmp, "/var/run", "unix"):
        if detail.startswith(prefix) or f":{prefix}" in detail:
            return True
    return False


@contextmanager
def audited(label: str = "run"):
    audit = EgressAudit().install()
    yield audit
    print(json.dumps(audit.report(label), indent=2), file=sys.stderr)


def positive_control(url: str = "https://example.com") -> Dict:
    """Prove the instrument works: make one real outbound call and show it caught."""
    import urllib.request

    audit = EgressAudit().install()
    try:
        urllib.request.urlopen(url, timeout=10).read(64)
    except Exception as e:
        pass
    rep = audit.report("positive_control")
    rep["note"] = "instrument validation: a non-zero count here is the expected result"
    return rep


def save(report: Dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))
