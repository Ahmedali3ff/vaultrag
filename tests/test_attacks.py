"""Behavioural tests for the inversion attacks.

These use a bag-of-words embedder, which makes the mechanism visible: a linear
inversion can genuinely learn it, and a rotation genuinely breaks that transfer.
That is the claim the project makes, tested at the level where it can be tested
without a 67 MB model download.
"""
from __future__ import annotations

import hashlib

import numpy as np

from vaultrag import attacks as A
from vaultrag.privacy import ProtectionConfig, protect

# A vocabulary large enough that guessing six of two hundred is not a strategy:
# with 30 words the chance floor is about 0.2 F1, which would hide the effect.
_SYL = ["ba", "ko", "ri", "tu", "ne", "sa", "lo", "mi", "da", "fe", "go", "hu"]
VOCAB = [f"{a}{b}{c}" for a in _SYL for b in _SYL for c in _SYL][:200]


def _sentences(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(VOCAB, size=6, replace=False)) for _ in range(n)]


class BagEmbedder:
    """Normalised hashed bag of words: learnable, deterministic, no download."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts, batch_size: int = 32):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.split():
                h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big") % self.dim
                out[i, h] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def test_plain_embeddings_leak_and_rotation_stops_the_transfer():
    emb = BagEmbedder()
    pool, targets = _sentences(400, 0), _sentences(100, 1)
    pool_v, target_v = emb.embed(pool), emb.embed(targets)
    vocab = A.build_vocab(pool, max_terms=250)

    inv = A.LinearInversion(vocab).fit(pool_v, pool)
    # six predictions, six true tokens: the guess budget matches the sentence, so
    # the score measures recovery rather than the size of the candidate list
    plain = inv.run(target_v, targets, "plain", top_k=6)
    rotated = inv.run(protect(target_v, ProtectionConfig("r", rotate=True), "k"), targets, "rotated", top_k=6)

    # chance is about 0.03 F1 here (six guesses from a two-hundred word vocabulary)
    assert plain.token_f1_mean > 0.30, "a linear inversion should recover tokens from plain vectors"
    assert rotated.token_f1_mean < 0.10, "rotation should break transfer inversion"
    assert plain.token_f1_mean > 3 * rotated.token_f1_mean, "the contrast is the result"


def test_dictionary_attack_recovers_a_near_neighbour():
    emb = BagEmbedder()
    pool = _sentences(200, 0)
    pool_v = emb.embed(pool)
    attack = A.DictionaryAttack(pool_v, pool)
    res = attack.run(pool_v[:5], pool[:5], "plain")
    assert res.token_f1_mean > 0.9, "a vector's own text should be its nearest neighbour"


def test_greedy_attack_cannot_start_against_a_rotated_vault():
    emb = BagEmbedder()
    texts = _sentences(20, 0)
    greedy = A.GreedyInversion(texts, VOCAB, slots=2, candidates=5, targets=2)
    greedy._embed = emb.embed
    vectors = emb.embed(texts)
    res = greedy.run(vectors, texts, ProtectionConfig("r", rotate=True), "k")
    assert res["applicable"] is False
    assert "key" in res["reason"]
    assert res["token_f1_mean"] == 0.0


def test_greedy_attack_runs_when_the_key_is_assumed():
    emb = BagEmbedder()
    texts = _sentences(20, 0)
    greedy = A.GreedyInversion(texts, VOCAB, slots=2, candidates=5, targets=2)
    greedy._embed = emb.embed
    vectors = emb.embed(texts)
    res = greedy.run(vectors, texts, ProtectionConfig("r", rotate=True), "k", assume_key=True)
    assert res["applicable"] is True and res["n_targets"] == 2


def test_alignment_attack_recovers_the_map_from_enough_pairs():
    emb = BagEmbedder()
    pool = _sentences(300, 0)
    plain = emb.embed(pool)
    stored = protect(plain, ProtectionConfig("r", rotate=True), "k")
    attack = A.AlignmentAttack(plain, stored)
    _, cos_none = attack.fit_map(5)
    _, cos_many = attack.fit_map(200)
    assert cos_many > cos_none
