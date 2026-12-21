import zipfile

import numpy as np

from vaultrag import experiments as E
from vaultrag import index as vindex
from vaultrag.corpus import save_corpus


def _build(corpus, tmp_config, embedder):
    save_corpus(corpus, tmp_config / "corpus" / "recursive")
    from vaultrag import config as C
    db = C.db_path("stub")
    col = vindex.create_collection(vindex.client(db), "vault")
    vecs = embedder().embed([c.text for c in corpus.chunks])
    vindex.add_batch(col, [c.chunk_id for c in corpus.chunks], vecs,
                     [c.text for c in corpus.chunks], [{"doc_id": c.doc_id} for c in corpus.chunks])
    return db, col, vecs


def test_index_holds_exactly_the_corpus(corpus, tmp_config, stub_embedder):
    db, col, _ = _build(corpus, tmp_config, stub_embedder)
    assert col.count() == len(corpus.chunks)
    ids = set(col.get(include=[])["ids"])
    assert ids == {c.chunk_id for c in corpus.chunks}


def test_query_never_returns_a_foreign_id(corpus, tmp_config, stub_embedder):
    db, col, vecs = _build(corpus, tmp_config, stub_embedder)
    hits = vindex.query(col, vecs[:5], k=5)
    known = {c.chunk_id for c in corpus.chunks}
    for row in hits:
        assert {h["id"] for h in row} <= known


def test_a_verbatim_chunk_retrieves_itself(corpus, tmp_config, stub_embedder):
    db, col, vecs = _build(corpus, tmp_config, stub_embedder)
    hits = vindex.query(col, vecs[:1], k=1)
    assert hits[0][0]["id"] == corpus.chunks[0].chunk_id
    assert hits[0][0]["distance"] < 1e-5


def test_export_import_round_trip_is_lossless(corpus, tmp_config, stub_embedder):
    """The corruption check: what we publish must open as what we built."""
    db, col, _ = _build(corpus, tmp_config, stub_embedder)
    report = E.export_chroma(model="stub")
    assert Path(report["zip"]).exists()
    with zipfile.ZipFile(report["zip"]) as z:
        assert "vaultrag_chroma/manifest.json" in z.namelist()
        assert z.testzip() is None

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(report["zip"]) as z:
            z.extractall(tmp)
        fresh = vindex.client(f"{tmp}/vaultrag_chroma").get_collection("vault")
        assert fresh.count() == col.count()
        assert set(fresh.get(include=[])["ids"]) == set(col.get(include=[])["ids"])
        got = fresh.get(include=["embeddings"])
        original = col.get(include=["embeddings"])
        a = np.asarray(got["embeddings"]); b = np.asarray(original["embeddings"])
        assert a.shape == b.shape
        assert np.allclose(np.sort(a, axis=0), np.sort(b, axis=0), atol=1e-5)


from pathlib import Path  # noqa: E402  (used above)
