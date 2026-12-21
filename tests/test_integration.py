"""One test with the real ONNX model, so the suite is not only stubs.

Marked slow because it downloads the embedding model on a cold machine. The
assertion is deliberately a property that must hold for any working embedder:
a chunk retrieved by its own text is itself, at distance zero.
"""
import numpy as np
import pytest

from vaultrag import index as vindex
from vaultrag.corpus import save_corpus
from vaultrag.embed import Embedder, MODELS


@pytest.mark.slow
def test_real_model_builds_a_searchable_index(corpus, tmp_config):
    from vaultrag import config as C

    save_corpus(corpus, C.corpus_path("recursive"))
    emb = Embedder("bge_small")
    vecs = emb.embed([c.text for c in corpus.chunks], batch_size=16)
    assert vecs.shape == (len(corpus.chunks), MODELS["bge_small"]["dim"])
    assert np.isfinite(vecs).all()

    col = vindex.create_collection(vindex.client(C.db_path("bge_small")), "vault")
    vindex.add_batch(col, [c.chunk_id for c in corpus.chunks], vecs,
                     [c.text for c in corpus.chunks], [{"doc_id": c.doc_id} for c in corpus.chunks])
    assert col.count() == len(corpus.chunks)

    q = emb.embed([corpus.chunks[0].text])
    hits = vindex.query(col, q, k=1)
    assert hits[0][0]["id"] == corpus.chunks[0].chunk_id
    assert hits[0][0]["distance"] < 1e-3
