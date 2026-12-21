"""Fetch public PubMed abstracts to use as retrieval distractors (NCBI E-utilities)."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_TERM = (
    '(hasabstract[text] AND english[lang] AND ("2019/01/01"[PDAT] : "2024/12/31"[PDAT]) '
    'AND ("randomized controlled trial"[pt] OR "review"[pt] OR "clinical trial"[pt] '
    'OR "observational study"[pt]))'
)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "vaultrag-research/0.2"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def esearch(term: str, retmax: int) -> List[str]:
    q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmax": retmax,
                                "retmode": "json", "sort": "relevance"})
    return json.loads(_get(f"{BASE}/esearch.fcgi?{q}"))["esearchresult"]["idlist"]


def efetch(ids: List[str]) -> List[Dict]:
    q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml", "rettype": "abstract"})
    root = ET.fromstring(_get(f"{BASE}/efetch.fcgi?{q}"))
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label, txt = ab.get("Label"), "".join(ab.itertext()).strip()
            if txt:
                parts.append(f"{label}: {txt}" if label else txt)
        body = " ".join(parts).strip()
        if pmid and body:
            out.append({"pmid": pmid, "title": title.strip(), "text": f"{title.strip()} {body}".strip()})
    return out


def fetch_abstracts(n: int = 2500, term: str = DEFAULT_TERM) -> List[Dict]:
    ids = esearch(term, n)
    rows: List[Dict] = []
    for i in range(0, len(ids), 200):
        batch = ids[i : i + 200]
        for attempt in range(3):
            try:
                rows.extend(efetch(batch))
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
        time.sleep(0.4)
    return rows
