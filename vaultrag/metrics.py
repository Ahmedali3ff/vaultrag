"""Retrieval metrics with binary relevance, computed at document level.

A retrieved chunk counts as a hit when its parent paragraph is one of the
question's gold paragraphs. Document-level scoring matches how a RAG system is
actually judged: what matters is whether the right evidence reached the prompt.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence


def _hits(ranked_docs: Sequence[str], gold: Iterable[str]) -> List[int]:
    g = set(gold)
    return [1 if d in g else 0 for d in ranked_docs]


def recall_at_k(ranked_docs: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    if not g:
        return 0.0
    return len(g & set(ranked_docs[:k])) / len(g)


def hit_at_k(ranked_docs: Sequence[str], gold: Iterable[str], k: int) -> float:
    return 1.0 if set(ranked_docs[:k]) & set(gold) else 0.0


def mrr_at_k(ranked_docs: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    for i, d in enumerate(ranked_docs[:k], start=1):
        if d in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_docs: Sequence[str], gold: Iterable[str], k: int) -> float:
    rel = _hits(ranked_docs[:k], gold)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(set(gold)), k)))
    return dcg / ideal if ideal else 0.0


def aggregate(rows: List[Dict], ks: Sequence[int] = (1, 5, 10)) -> Dict[str, float]:
    """rows: [{ranked_docs, gold_doc_ids}] -> averaged metrics."""
    out: Dict[str, float] = {}
    n = max(1, len(rows))
    for k in ks:
        out[f"recall@{k}"] = round(sum(recall_at_k(r["ranked_docs"], r["gold_doc_ids"], k) for r in rows) / n, 4)
        out[f"hit@{k}"] = round(sum(hit_at_k(r["ranked_docs"], r["gold_doc_ids"], k) for r in rows) / n, 4)
        out[f"mrr@{k}"] = round(sum(mrr_at_k(r["ranked_docs"], r["gold_doc_ids"], k) for r in rows) / n, 4)
        out[f"ndcg@{k}"] = round(sum(ndcg_at_k(r["ranked_docs"], r["gold_doc_ids"], k) for r in rows) / n, 4)
    out["n_queries"] = len(rows)
    return out
