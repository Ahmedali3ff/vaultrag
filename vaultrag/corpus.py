"""Corpus construction: PubMedQA -> documents -> chunks -> golden set.

The corpus is public (PubMedQA, Jin et al. 2019) so judges can reproduce every
number. Each question ships with the PubMed abstract paragraphs that answer it,
which gives us gold labels for retrieval without any hand annotation.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class Doc:
    doc_id: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    n_words: int


@dataclass
class Corpus:
    docs: List[Doc]
    chunks: List[Chunk]
    queries: List[Dict]          # [{qid, question, gold_doc_ids}]
    chunk_strategy: str
    stats: Dict[str, float] = field(default_factory=dict)


def _h(text: str, n: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def load_pubmedqa(path: str | Path) -> List[Dict]:
    """Load ori_pqal.json (1000 expert-labelled questions)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for qid, row in raw.items():
        out.append(
            {
                "qid": qid,
                "question": row["QUESTION"].strip(),
                "contexts": [c.strip() for c in row.get("CONTEXTS", []) if c and c.strip()],
                "label": row.get("final_decision"),
                "year": row.get("YEAR"),
                "meshes": row.get("MESHES", []),
            }
        )
    return out


def build_docs(records: Sequence[Dict]) -> tuple[List[Doc], Dict[str, List[str]]]:
    """Deduplicate context paragraphs across questions; keep the gold mapping."""
    by_hash: Dict[str, Doc] = {}
    gold: Dict[str, List[str]] = {}
    for rec in records:
        ids = []
        for ctx in rec["contexts"]:
            doc_id = "d" + _h(ctx)
            if doc_id not in by_hash:
                by_hash[doc_id] = Doc(doc_id=doc_id, text=ctx)
            ids.append(doc_id)
        gold[rec["qid"]] = sorted(set(ids))
    return list(by_hash.values()), gold


def _pack(sentences: List[str], size: int, overlap: int) -> List[str]:
    """Greedy sentence packing into ~`size`-word windows with sentence overlap."""
    out, buf, buf_words = [], [], 0
    for s in sentences:
        w = len(s.split())
        if buf and buf_words + w > size:
            out.append(" ".join(buf))
            buf = buf[-overlap:] if overlap else []
            buf_words = sum(len(x.split()) for x in buf)
        buf.append(s)
        buf_words += w
    if buf:
        out.append(" ".join(buf))
    return [c for c in out if c.strip()]


def chunk_text(text: str, strategy: str, size: int = 120, overlap: int = 1) -> List[str]:
    """Chunk one document. Strategies differ in what they respect."""
    if strategy == "sentence":
        return [s for s in _SENT_RE.split(text) if len(s.split()) >= 4]
    if strategy == "fixed":
        words = text.split()
        step = max(1, size - overlap * 30)
        return [" ".join(words[i : i + size]) for i in range(0, len(words), step)]
    if strategy == "recursive":
        sents = [s for s in _SENT_RE.split(text) if s.strip()]
        return _pack(sents, size, overlap)
    raise ValueError(f"unknown chunk strategy: {strategy}")


def build_corpus(
    records: Sequence[Dict],
    strategy: str = "recursive",
    size: int = 120,
    overlap: int = 1,
    min_words: int = 8,
    extra_texts: Sequence[str] = (),
) -> Corpus:
    docs, gold = build_docs(records)
    seen = {d.doc_id for d in docs}
    for text in extra_texts:
        text = (text or "").strip()
        if len(text.split()) < 20:
            continue
        doc_id = "x" + _h(text)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append(Doc(doc_id=doc_id, text=text))
    chunks: List[Chunk] = []
    for doc in docs:
        for i, ctext in enumerate(chunk_text(doc.text, strategy, size, overlap)):
            if len(ctext.split()) < min_words:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_c{i:03d}",
                    doc_id=doc.doc_id,
                    index=i,
                    text=ctext,
                    n_words=len(ctext.split()),
                )
            )
    queries = [
        {"qid": r["qid"], "question": r["question"], "gold_doc_ids": gold[r["qid"]]}
        for r in records
    ]
    words = [c.n_words for c in chunks]
    stats = {
        "n_questions": len(queries),
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "words_per_chunk_mean": round(sum(words) / max(1, len(words)), 1),
        "words_per_chunk_p95": sorted(words)[int(0.95 * (len(words) - 1))] if words else 0,
        "chunks_per_doc_mean": round(len(chunks) / max(1, len(docs)), 2),
    }
    return Corpus(docs=docs, chunks=chunks, queries=queries, chunk_strategy=strategy, stats=stats)


def save_corpus(corpus: Corpus, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c.__dict__, ensure_ascii=False) for c in corpus.chunks), encoding="utf-8"
    )
    (out / "queries.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in corpus.queries), encoding="utf-8"
    )
    (out / "stats.json").write_text(json.dumps(corpus.stats, indent=2), encoding="utf-8")


def load_chunks(path: str | Path) -> List[Chunk]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [Chunk(**r) for r in rows]


def load_queries(path: str | Path) -> List[Dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
