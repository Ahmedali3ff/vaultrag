#!/usr/bin/env python3
"""Fail if a document states a number that results/*.json does not support."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaultrag.claims import check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    failures = check(ROOT)
    if failures:
        print(f"FAILED: {len(failures)} measured number(s) missing from the documents")
        for doc, num in failures:
            print(f"  - {num} missing from {doc}")
        sys.exit(1)
    print("PASSED: every checked number in the documents matches results/*.json")


if __name__ == "__main__":
    main()
