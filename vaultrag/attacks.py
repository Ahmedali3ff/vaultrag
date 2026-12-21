"""Embedding-inversion attacks used to measure what the database leaks.

Three attacks, weakest to strongest:

1. DictionaryAttack  - embed a public sentence pool, take the nearest neighbour of
   each stored vector, and score how much of the original text comes back. This is
   the attack anyone can run with no training at all.
2. LinearInversion   - ridge regression from the stored vector to a bag of content
   words, trained on public text. This is the attack family from Song & Raghunathan
   (2020) and Morris et al. (2023): embeddings leak far more text than people expect.
3. AlignmentAttack   - assumes the attacker also obtained k aligned (plaintext,
   stored-vector) pairs, fits the linear map between them, and then re-runs
   LinearInversion. Sweeping k is how we find the point where rotation stops helping.

Every attack is scored with token-level F1 against the true content words of the
target documents, so the numbers are comparable across configurations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

STOP = set(
    """a an the of and or in on for to with by from as at is are was were be been being that this these those it its
    we our us they their them he she his her not no nor but if then than so such can could may might must should would
    will shall do does did done have has had also more most less least very much many few some any all both each other
    into over under between within without about after before during while where when which who whom what how why""".split()
)
_TOKEN_RE = re.compile(r"[a-z][a-z\-]{2,}")


def content_tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOP]


def token_f1(pred: Sequence[str], truth: Sequence[str]) -> float:
    p, t = set(pred), set(truth)
    if not p or not t:
        return 0.0
    tp = len(p & t)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(t)
    return 2 * prec * rec / (prec + rec)


@dataclass
class AttackResult:
    name: str
    config: str
    token_f1_mean: float
    token_f1_p90: float
    exact_doc_recovered: float
    n_targets: int

    def to_dict(self) -> Dict:
        return self.__dict__


def _p90(xs: Sequence[float]) -> float:
    return float(np.percentile(xs, 90)) if len(xs) else 0.0


class DictionaryAttack:
    """Nearest-neighbour recovery against a public sentence pool."""

    def __init__(self, pool_vectors: np.ndarray, pool_texts: Sequence[str]):
        self.v = pool_vectors / np.linalg.norm(pool_vectors, axis=1, keepdims=True)
        self.texts = list(pool_texts)

    def run(self, target_vectors: np.ndarray, target_texts: Sequence[str], config: str, top: int = 1) -> AttackResult:
        t = target_vectors / np.linalg.norm(target_vectors, axis=1, keepdims=True)
        sims = t @ self.v.T
        idx = np.argpartition(-sims, top, axis=1)[:, :top]
        scores = []
        for row, truth in zip(idx, target_texts):
            recovered = []
            for j in row:
                recovered.extend(content_tokens(self.texts[j]))
            scores.append(token_f1(recovered, content_tokens(truth)))
        return AttackResult(
            name="dictionary", config=config,
            token_f1_mean=round(float(np.mean(scores)), 4),
            token_f1_p90=round(_p90(scores), 4),
            exact_doc_recovered=round(float(np.mean([s >= 0.5 for s in scores])), 4),
            n_targets=len(scores),
        )


class LinearInversion:
    """Ridge regression from vectors to a content-word vocabulary."""

    def __init__(self, vocab: Sequence[str], alpha: float = 1.0):
        self.vocab = list(vocab)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.alpha = alpha
        self.W: np.ndarray | None = None

    def _bag(self, texts: Sequence[str]) -> np.ndarray:
        Y = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in set(content_tokens(t)):
                j = self.index.get(w)
                if j is not None:
                    Y[i, j] = 1.0
        return Y

    def fit(self, vectors: np.ndarray, texts: Sequence[str]) -> "LinearInversion":
        from sklearn.linear_model import Ridge

        Y = self._bag(texts)
        self.model = Ridge(alpha=self.alpha, fit_intercept=True, solver="lsqr")
        self.model.fit(vectors, Y)
        return self

    def predict_tokens(self, vectors: np.ndarray, top_k: int = 25) -> List[List[str]]:
        scores = self.model.predict(vectors)
        out = []
        for row in scores:
            idx = np.argpartition(-row, top_k)[:top_k]
            out.append([self.vocab[j] for j in idx if row[j] > 0.15])
        return out

    def run(self, vectors: np.ndarray, texts: Sequence[str], config: str, top_k: int = 25) -> AttackResult:
        preds = self.predict_tokens(vectors, top_k=top_k)
        scores = [token_f1(p, content_tokens(t)) for p, t in zip(preds, texts)]
        return AttackResult(
            name="linear_inversion", config=config,
            token_f1_mean=round(float(np.mean(scores)), 4),
            token_f1_p90=round(_p90(scores), 4),
            exact_doc_recovered=round(float(np.mean([s >= 0.5 for s in scores])), 4),
            n_targets=len(scores),
        )


class AlignmentAttack:
    """How many aligned pairs does an attacker need to undo the rotation?

    Fits a linear map A such that A @ stored_vector ~ plaintext_vector using k
    pairs, then reports how close the recovered plaintext vectors get to the real
    ones (cosine) and how much text the inversion recovers through them.
    """

    def __init__(self, plain: np.ndarray, stored: np.ndarray):
        self.plain = plain
        self.stored = stored

    def fit_map(self, k: int, seed: int = 0) -> Tuple[np.ndarray, float]:
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.stored), size=min(k, len(self.stored)), replace=False)
        model = Ridge(alpha=1e-3, fit_intercept=False)
        model.fit(self.stored[idx], self.plain[idx])
        pred = model.predict(self.stored)
        cos = _row_cosine(pred, self.plain)
        return model, float(np.mean(cos))


def _row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.sum(a * b, axis=1)


def build_vocab(texts: Sequence[str], max_terms: int = 800) -> List[str]:
    from collections import Counter

    c = Counter()
    for t in texts:
        c.update(set(content_tokens(t)))
    return [w for w, _ in c.most_common(max_terms)]
