from vaultrag.corpus import build_corpus, chunk_text


def test_gold_docs_all_exist(corpus):
    doc_ids = {d.doc_id for d in corpus.docs}
    for q in corpus.queries:
        assert q["gold_doc_ids"], f"query {q['qid']} has no gold documents"
        assert set(q["gold_doc_ids"]) <= doc_ids


def test_duplicate_contexts_are_deduplicated(records):
    dup = [dict(records[0]), dict(records[0])]
    corpus = build_corpus(dup, strategy="recursive", size=40)
    assert len(corpus.docs) == 1


def test_chunk_ids_are_unique(corpus):
    ids = [c.chunk_id for c in corpus.chunks]
    assert len(ids) == len(set(ids))


def test_chunk_strategies_differ():
    text = ("First sentence about cells. Second sentence about plants and light. "
            "Third sentence about water and soil. Fourth sentence about growth.")
    assert chunk_text(text, "sentence") != chunk_text(text, "fixed", size=6)
    assert all(len(c.split()) <= 6 for c in chunk_text(text, "fixed", size=6))


def test_recursive_chunks_respect_size():
    text = " ".join(f"Sentence number {i} with a few words." for i in range(30))
    chunks = chunk_text(text, "recursive", size=20, overlap=1)
    assert chunks and max(len(c.split()) for c in chunks) <= 30


def test_stats_match_corpus(corpus):
    assert corpus.stats["n_docs"] == len(corpus.docs)
    assert corpus.stats["n_chunks"] == len(corpus.chunks)
    assert corpus.stats["n_questions"] == len(corpus.queries)
