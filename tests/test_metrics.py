import pytest

from vaultrag.metrics import aggregate, hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k


def test_recall_counts_gold_documents():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1.0
    assert recall_at_k(["a", "b"], ["c"], 2) == 0.0
    assert recall_at_k(["a", "b"], ["a", "b", "c"], 2) == pytest.approx(2 / 3)


def test_hit_and_mrr():
    assert hit_at_k(["x", "a"], ["a"], 1) == 0.0
    assert hit_at_k(["x", "a"], ["a"], 2) == 1.0
    assert mrr_at_k(["x", "a"], ["a"], 5) == 0.5
    assert mrr_at_k(["a"], ["a"], 5) == 1.0


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], ["a"], 2) < 1.0


def test_aggregate_shape():
    rows = [{"ranked_docs": ["a"], "gold_doc_ids": ["a"]},
            {"ranked_docs": ["b"], "gold_doc_ids": ["a"]}]
    m = aggregate(rows, ks=(1, 5))
    assert m["n_queries"] == 2
    assert m["recall@1"] == 0.5
    assert m["hit@1"] == 0.5
