"""Every experiment as a function. The CLI is a thin wrapper around this module.

Nothing here prints prose a caller has to parse: each function returns a dict,
writes it to results/ when asked, and the CLI decides how to show it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from . import config as C
from . import index as vindex
from .corpus import build_corpus, load_chunks, load_pubmedqa, load_queries, save_corpus
from .embed import DEFAULT_MODEL, MODELS, Embedder
from .metrics import aggregate
from .paths import user_path
from .privacy import CONFIGS, protect, protect_query


def _write(payload: Dict, out: str | Path | None) -> Dict:
    if out:
        path = user_path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))
    return payload


# ---------------------------------------------------------------- data + corpus
def fetch_data(n: int = 2500, distractors: int = C.DEFAULT_DISTRACTORS, force: bool = False) -> Dict:
    """Download PubMedQA and the PubMed distractor abstracts, caching both."""
    C.RAW.mkdir(parents=True, exist_ok=True)
    pq = C.RAW / "ori_pqal.json"
    if force or not pq.exists():
        urllib.request.urlretrieve(C.PUBMEDQA_URL, pq)
    dist = C.RAW / f"pubmed_distractors_{distractors}.json"
    if force or not dist.exists():
        from .fetch_pubmed import fetch_abstracts
        rows = fetch_abstracts(n)
        json.dump(rows[:distractors], dist.open("w"))
    return {"pubmedqa": str(pq), "distractors": str(dist)}


def prepare_corpus(strategy: str = C.DEFAULT_STRATEGY, size: int = C.DEFAULT_CHUNK_WORDS,
                   distractors: int = C.DEFAULT_DISTRACTORS, questions: int = 0,
                   variant: str | None = None, force: bool = False) -> Dict:
    """questions > 0 builds a declared subset, used for the cross-model comparison.

    `strategy` is the chunker; `variant` is the directory the corpus is written to,
    so a subset can live beside the full corpus without renaming the chunker.
    """
    records = load_pubmedqa(C.RAW / "ori_pqal.json")
    if questions:
        records = records[:questions]
    extra: Sequence[str] = ()
    dist = C.RAW / f"pubmed_distractors_{distractors}.json"
    if not dist.exists():                      # fall back to the largest cached fetch
        cached = sorted(C.RAW.glob("pubmed_distractors_*.json"))
        if cached:
            dist = cached[-1]
    if dist.exists():
        extra = [r["text"] for r in json.loads(dist.read_text())][:distractors]
    target = C.corpus_path(variant or strategy)
    previous = target / "stats.json"
    if previous.exists() and not force:
        prev = json.loads(previous.read_text())
        if int(prev.get("n_questions", -1)) != len(records):
            raise ValueError(
                f"{target} already holds a corpus built from {prev.get('n_questions')} questions; "
                f"this run would rebuild it from {len(records)}. Pass --force to overwrite.")
    corpus = build_corpus(records, strategy=strategy, size=size, extra_texts=extra)
    save_corpus(corpus, C.corpus_path(variant or strategy))
    return {**corpus.stats, "variant": variant or strategy}


# ---------------------------------------------------------------- index + vectors
def build_index(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
                batch: int = 32, max_seconds: float = 1e9) -> Dict:
    """Embed the corpus into ChromaDB. Resumable: safe to re-run after a stop."""
    chunks = load_chunks(C.corpus_path(strategy) / "chunks.jsonl")
    db = C.db_path(model, strategy)
    state_path = db / "build_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": 0}

    cli = vindex.client(db)
    col = vindex.create_collection(cli, "vault")
    emb = Embedder(model)
    t0, done, start_done = time.time(), state["done"], state["done"]
    while done < len(chunks) and time.time() - t0 < max_seconds:
        b = chunks[done : done + batch]
        vecs = emb.embed([c.text for c in b], batch_size=batch)
        vindex.add_batch(col, [c.chunk_id for c in b], vecs, [c.text for c in b],
                         [{"doc_id": c.doc_id, "chunk_index": c.index, "n_words": c.n_words} for c in b])
        done += len(b)
        state["done"] = done
        state_path.write_text(json.dumps(state))
        if done % (batch * 8) < batch:
            rate = (done - start_done) / max(1e-6, time.time() - t0)
            print(f"  {done}/{len(chunks)} chunks  {rate:.1f}/s", flush=True)
    return {"db": str(db), "n_vectors": col.count(), "n_expected": len(chunks),
            "complete": col.count() >= len(chunks), "seconds": round(time.time() - t0, 1)}


def export_vectors(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY) -> Dict:
    cli = vindex.client(C.db_path(model, strategy))
    col = cli.get_collection("vault")
    got = col.get(include=["embeddings", "documents", "metadatas"])
    order = np.argsort(got["ids"])
    out = C.vectors_path(model, strategy)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        vectors=np.asarray(got["embeddings"], dtype=np.float32)[order],
        doc_ids=np.array([got["metadatas"][i]["doc_id"] for i in order]),
        texts=np.array([got["documents"][i] for i in order]),
        ids=np.array([got["ids"][i] for i in order]),
    )
    return {"out": str(out), "n": len(got["ids"]), "dim": int(np.asarray(got["embeddings"]).shape[1])}


# ---------------------------------------------------------------- retrieval
def eval_baseline(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
                  k: int = 10, limit: int = 0, ef_search: int | None = None,
                  out: str | Path | None = None) -> Dict:
    queries = load_queries(C.corpus_path(strategy) / "queries.jsonl")
    if limit:
        queries = queries[:limit]
    cli = vindex.client(C.db_path(model, strategy))
    col = cli.get_collection("vault")
    emb = Embedder(model)
    qv = emb.embed([q["question"] for q in queries], batch_size=32)
    t0 = time.time()
    res = vindex.query(col, qv, k=k, ef_search=ef_search)
    elapsed = (time.time() - t0) * 1000.0
    rows = []
    for q, hits in zip(queries, res):
        seen, docs = set(), []
        for h in hits:
            d = h["metadata"]["doc_id"]
            if d not in seen:
                seen.add(d); docs.append(d)
        rows.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
    metrics = aggregate(rows, ks=(1, 5, 10))
    metrics.update({"n_vectors": col.count(), "model": model, "chunk_strategy": strategy,
                    "ef_search": ef_search, "latency_ms_mean": round(elapsed / max(1, len(queries)), 2),
                    "db_bytes": vindex.db_size_bytes(C.db_path(model, strategy))})
    return _write({"metrics": metrics, "rows": rows}, out)


def run_frontier(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
                 queries: int = 300, key: str = C.DEFAULT_KEY, k: int = 10,
                 out: str | Path | None = None) -> Dict:
    d = np.load(C.vectors_path(model, strategy), allow_pickle=True)
    vecs, ids, doc_ids = d["vectors"], [str(i) for i in d["ids"]], [str(x) for x in d["doc_ids"]]
    qs = load_queries(C.corpus_path(strategy) / "queries.jsonl")[:queries]
    cache = C.VECTORS / f"query_vectors_{model}_{strategy}.npz"
    if cache.exists() and int(np.load(cache)["n"]) >= len(qs):
        qv = np.load(cache)["vectors"][: len(qs)]
    else:
        qv = Embedder(model).embed([q["question"] for q in qs], batch_size=32)
        np.savez_compressed(cache, vectors=qv, n=len(qs))

    rows = []
    for cfg in CONFIGS:
        with tempfile.TemporaryDirectory(prefix=f"vaultrag_frontier_{cfg.name}_") as _tmp:
            db = Path(_tmp) / "db"
            col = vindex.create_collection(vindex.client(db), "vault")
            pv = protect(vecs, cfg, key, seed=0)
            for i in range(0, len(pv), 512):
                vindex.add_batch(col, ids[i : i + 512], pv[i : i + 512], [""] * len(pv[i : i + 512]),
                                 [{"doc_id": x} for x in doc_ids[i : i + 512]])
            pq = protect_query(qv, cfg, key) if cfg.rotate else qv
            t0 = time.time()
            res = vindex.query(col, pq, k=k)
            lat = (time.time() - t0) * 1000 / len(pq)
            rows_q = []
            for q, hits in zip(qs, res):
                seen, docs = set(), []
                for h in hits:
                    dd = h["metadata"]["doc_id"]
                    if dd not in seen:
                        seen.add(dd); docs.append(dd)
                rows_q.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
            m = aggregate(rows_q, ks=(1, 5, 10))
            m.update({"config": cfg.name, "latency_ms": round(lat, 2), "model": model})
            rows.append(m)
    return _write({"n_queries": len(qs), "n_vectors": len(vecs), "model": model, "rows": rows}, out)


def sweep_hnsw(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
               queries: int = 100, k: int = 10, out: str | Path | None = None) -> Dict:
    from .attacks import _row_cosine  # noqa: F401  (kept for parity with older runs)
    d = np.load(C.vectors_path(model, strategy), allow_pickle=True)
    vecs, ids = d["vectors"], [str(i) for i in d["ids"]]
    rng = np.random.default_rng(3)
    qi = rng.choice(len(vecs), size=min(queries, len(vecs)), replace=False)
    qv = vecs[qi]
    qn = qv / (np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9)
    vn = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    exact = np.argpartition(-(qn @ vn.T), k, axis=1)[:, :k]

    rows = []
    for m in (8, 16, 32):
        for efc in (100, 200):
            with tempfile.TemporaryDirectory(prefix=f"vaultrag_sweep_m{m}_efc{efc}_") as _tmp:
                db = Path(_tmp) / "db"
                col = vindex.create_collection(vindex.client(db), "vault",
                                               {"max_neighbors": m, "ef_construction": efc})
                t0 = time.time()
                for i in range(0, len(vecs), 512):
                    vindex.add_batch(col, ids[i : i + 512], vecs[i : i + 512],
                                     [""] * len(vecs[i : i + 512]), [{"doc_id": "x"}] * len(vecs[i : i + 512]))
                build_s = time.time() - t0
                for efs in (10, 50, 100, 200):
                    t1 = time.time()
                    res = vindex.query(col, qv, k=k, ef_search=efs)
                    lat = (time.time() - t1) * 1000 / len(qv)
                    id2i = {x: i for i, x in enumerate(ids)}
                    rec = [len({id2i[h["id"]] for h in hits} & set(g.tolist())) / k for hits, g in zip(res, exact)]
                    rows.append({"M": m, "ef_construction": efc, "ef_search": efs,
                                 "build_seconds": round(build_s, 1),
                                 "db_mb": round(vindex.db_size_bytes(db) / 1e6, 1),
                                 "latency_ms": round(lat, 2), "recall_at_10": round(float(np.mean(rec)), 4)})
    return _write({"n_vectors": len(vecs), "model": model, "rows": rows}, out)


def compare_chunking(questions: int = 120, distractor_docs: int = 40, size: int = C.DEFAULT_CHUNK_WORDS,
                     model: str = DEFAULT_MODEL, out: str | Path | None = None) -> Dict:
    records = load_pubmedqa(C.RAW / "ori_pqal.json")[:questions]
    extra = [r["text"] for r in json.loads((C.RAW / "pubmed_distractors_1200.json").read_text())][:distractor_docs]
    emb = Embedder(model)
    out_path = user_path(out) if out else C.RESULTS / "chunking.json"
    rows = json.loads(out_path.read_text())["rows"] if out_path.exists() else []
    done = {r["strategy"] for r in rows}
    for strategy in ("fixed", "recursive", "sentence"):
        if strategy in done:
            continue
        corpus = build_corpus(records, strategy=strategy, size=size, overlap=1, extra_texts=extra)
        with tempfile.TemporaryDirectory(prefix=f"vaultrag_chunk_{strategy}_") as _tmp:
            db = Path(_tmp) / "db"
            col = vindex.create_collection(vindex.client(db), "vault")
            vecs = emb.embed([c.text for c in corpus.chunks], batch_size=32)
            for i in range(0, len(vecs), 512):
                b = corpus.chunks[i : i + 512]
                vindex.add_batch(col, [c.chunk_id for c in b], vecs[i : i + 512], [c.text for c in b],
                                 [{"doc_id": c.doc_id} for c in b])
            qv = emb.embed([q["question"] for q in corpus.queries], batch_size=32)
            res = vindex.query(col, qv, k=10)
            rows_q = []
            for q, hits in zip(corpus.queries, res):
                seen, docs = set(), []
                for h in hits:
                    dd = h["metadata"]["doc_id"]
                    if dd not in seen:
                        seen.add(dd); docs.append(dd)
                rows_q.append({"qid": q["qid"], "ranked_docs": docs, "gold_doc_ids": q["gold_doc_ids"]})
            m = aggregate(rows_q, ks=(1, 5, 10))
            m.update({"strategy": strategy, "target_words": size, **corpus.stats})
            rows.append(m)
        _write({"scope": {"questions": questions, "distractor_docs": distractor_docs,
                          "note": "subset, for strategy comparison only"}, "rows": rows}, out_path)
    return {"rows": rows}


def run_audit(queries: int = 8, out: str | Path | None = None, skip_control: bool = False) -> Dict:
    from . import audit as vaudit
    reports = [] if skip_control else [vaudit.positive_control()]
    audit = vaudit.EgressAudit().install()
    emb = Embedder("bge_small")
    chunks = load_chunks(C.corpus_path() / "chunks.jsonl")[:32]
    with tempfile.TemporaryDirectory(prefix="vaultrag_audit_") as _tmp:
        col = vindex.create_collection(vindex.client(Path(_tmp) / "db"), "audit")
        vecs = emb.embed([c.text for c in chunks], batch_size=16)
        vindex.add_batch(col, [c.chunk_id for c in chunks], vecs, [c.text for c in chunks],
                         [{"doc_id": c.doc_id} for c in chunks])
        for q in ["does mitochondria change during cell death", "what predicts mortality in sepsis"][:queries]:
            vindex.query(col, emb.embed([q], batch_size=1), k=5)
    reports.append(audit.report("ingest_and_query"))
    return _write({"instrument": "sys.addaudithook", "reports": reports,
                   "clean_run_external_connections": reports[-1]["external_connections"]}, out)


def export_chroma(model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
                  out: str | Path | None = None) -> Dict:
    import zipfile
    db = C.db_path(model, strategy)
    out_dir = user_path(out) if out else C.DIST
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = MODELS.get(model, {"yankee_name": model, "fastembed": model, "dim": None})
    manifest = {
        "name": "VaultRAG local vault",
        "format": "chromadb persistent directory (raw archive)",
        "collection": "vault",
        "embedding_model_yankee_name": spec["yankee_name"],
        "embedding_model_fastembed_id": spec["fastembed"],
        "embedding_dim": spec["dim"],
        "distance": "cosine",
        "import_instructions": (
            "Yankee AI > My Files > Collections > Import, then pick the collection; "
            f"select '{spec['yankee_name']}' as its embedding model before chatting."),
    }
    name = f"vaultrag_chroma_{model}"
    (out_dir / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    zip_path = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(db.rglob("*")):
            if p.is_file() and p.name != "build_state.json":
                z.write(p, arcname=str(Path("vaultrag_chroma") / p.relative_to(db)))
        z.writestr("vaultrag_chroma/manifest.json", json.dumps(manifest, indent=2))
    return {"zip": str(zip_path), "mb": round(zip_path.stat().st_size / 1e6, 2), "manifest": manifest}


def reproduce(stages: Sequence[str] = ("baseline", "frontier", "attacks", "sweep", "audit"),
              model: str = DEFAULT_MODEL, strategy: str = C.DEFAULT_STRATEGY,
              queries: int = 300, key: str = C.DEFAULT_KEY) -> Dict:
    """The one command a stranger runs. Assumes data/ and the index already exist."""
    out: Dict[str, Dict] = {}
    if "baseline" in stages:
        out["baseline"] = eval_baseline(model, strategy, out=C.RESULTS / "baseline.json")["metrics"]
    if "frontier" in stages:
        out["frontier"] = run_frontier(model, strategy, queries=queries, key=key,
                                       out=C.RESULTS / "frontier.json")["rows"]
    if "attacks" in stages:
        from .attack_runner import run_attacks
        out["attacks"] = run_attacks(model=model, strategy=strategy, key=key,
                                     out=C.RESULTS / "attacks.json")
    if "sweep" in stages:
        out["sweep"] = sweep_hnsw(model, strategy, out=C.RESULTS / "hnsw_sweep.json")["rows"]
    if "audit" in stages:
        out["audit"] = run_audit(out=C.RESULTS / "egress_audit.json")
    return out
