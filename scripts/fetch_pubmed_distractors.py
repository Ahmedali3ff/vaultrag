#!/usr/bin/env python3
"""Fetch public PubMed abstracts to use as retrieval distractors.

Gold evidence for the golden set comes from PubMedQA. These abstracts are not
answers to anything: they are plausible near-miss neighbours, which is what makes
Recall@K a real measurement instead of a formality. Cached to JSON so the corpus
is reproducible without hitting NCBI again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "vaultrag-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def esearch(term: str, retmax: int) -> list[str]:
    q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"})
    data = json.loads(_get(f"{BASE}/esearch.fcgi?{q}"))
    return data["esearchresult"]["idlist"]


def efetch(ids: list[str]) -> list[dict]:
    q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml", "rettype": "abstract"})
    root = ET.fromstring(_get(f"{BASE}/efetch.fcgi?{q}"))
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            txt = "".join(ab.itertext()).strip()
            if txt:
                parts.append(f"{label}: {txt}" if label else txt)
        body = " ".join(parts).strip()
        if pmid and body:
            out.append({"pmid": pmid, "title": title.strip(), "text": f"{title.strip()} {body}".strip()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data/raw/pubmed_distractors.json")
    ap.add_argument(
        "--term",
        default='(hasabstract[text] AND english[lang] AND ("2019/01/01"[PDAT] : "2024/12/31"[PDAT]))',
    )
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        print(f"cached: {out_path} ({len(json.loads(out_path.read_text()))} abstracts)")
        return
    ids = esearch(args.term, args.n)
    print(f"found {len(ids)} pmids", flush=True)
    rows: list[dict] = []
    for i in range(0, len(ids), 200):
        batch = ids[i : i + 200]
        for attempt in range(3):
            try:
                rows.extend(efetch(batch))
                break
            except Exception as e:  # network hiccup: back off and retry
                print(f"retry {attempt+1} on batch {i}: {e}", file=sys.stderr)
                time.sleep(2)
        print(f"{len(rows)} abstracts", flush=True)
        time.sleep(0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote {out_path} with {len(rows)} abstracts")


if __name__ == "__main__":
    main()
