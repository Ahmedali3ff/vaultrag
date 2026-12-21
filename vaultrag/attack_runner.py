"""Run every inversion attack across every protection configuration.

Design, stated so it can be attacked: the attacker's training pool and the target
documents are disjoint slices of the corpus. The attacker owns the plaintext of
the pool only, and for every configuration trains on *plain* embeddings, then
applies the result to the protected targets. That models the realistic case: the
attacker has the public model and public text, but not our key.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from . import config as C
from . import attacks as A
from .privacy import CONFIGS, protect


def run_attacks(model: str = "bge_small", strategy: str = C.DEFAULT_STRATEGY,
                key: str = C.DEFAULT_KEY, pool: int = 1200, targets: int = 300,
                vocab: int = 500, seed: int = 7, families: Sequence[str] = ("linear", "dictionary", "greedy"),
                out: str | Path | None = None) -> Dict:
    d = np.load(C.vectors_path(model, strategy), allow_pickle=True)
    vecs, texts = d["vectors"], [str(t) for t in d["texts"]]
    doc_ids = [str(x) for x in d["doc_ids"]]

    distractor_idx = np.array([i for i, x in enumerate(doc_ids) if x.startswith("x")])
    rng = np.random.default_rng(seed)
    rng.shuffle(distractor_idx)
    pool_idx = distractor_idx[:pool]
    target_idx = distractor_idx[pool : pool + targets]

    pool_texts = [texts[i] for i in pool_idx]
    target_texts = [texts[i] for i in target_idx]
    pool_vecs, target_vecs = vecs[pool_idx], vecs[target_idx]

    vocab_list = A.build_vocab(pool_texts, max_terms=vocab)
    results: Dict = {"setup": {"n_pool": len(pool_idx), "n_targets": len(target_idx),
                               "vocab": len(vocab_list), "model": model},
                     "configs": [], "alignment": []}

    dictionary = A.DictionaryAttack(pool_vecs, pool_texts) if "dictionary" in families else None
    linear = A.LinearInversion(vocab_list).fit(pool_vecs, pool_texts) if "linear" in families else None
    greedy = A.GreedyInversion(pool_texts, vocab_list, model=model) if "greedy" in families else None

    for cfg in CONFIGS:
        stored_targets = protect(target_vecs, cfg, key, seed=0)
        row: Dict = {"config": cfg.to_dict()}
        if linear is not None:
            row["linear_inversion"] = linear.run(stored_targets, target_texts, cfg.name).to_dict()
        if dictionary is not None:
            row["dictionary"] = dictionary.run(stored_targets, target_texts, cfg.name).to_dict()
        if greedy is not None:
            row["greedy"] = greedy.run(stored_targets, target_texts, cfg, key)
        results["configs"].append(row)

    # the same black-box attack with the key assumed leaked: an upper bound, not a claim
    if greedy is not None:
        rot_cfg = [c for c in CONFIGS if c.name == "rotated"][0]
        results["greedy_upper_bound"] = greedy.run(protect(target_vecs, rot_cfg, key, seed=0),
                                                   target_texts, rot_cfg, key, assume_key=True)

    # where the rotation breaks: aligned pairs -> recovered plaintext direction
    rot = [c for c in CONFIGS if c.name == "rotated"][0]
    stored_pool = protect(pool_vecs, rot, key, seed=0)
    stored_targets = protect(target_vecs, rot, key, seed=0)
    align = A.AlignmentAttack(pool_vecs, stored_pool)
    inv = A.LinearInversion(vocab_list).fit(pool_vecs, pool_texts)
    for k in (0, 5, 10, 25, 50, 100, 250):
        if k == 0:
            cos, recovered = float(np.mean(A._row_cosine(stored_targets, target_vecs))), stored_targets
        else:
            mapper, cos = align.fit_map(k)
            recovered = mapper.predict(stored_targets).astype(np.float32)
        preds = inv.predict_tokens(recovered)
        f1 = float(np.mean([A.token_f1(p, A.content_tokens(t)) for p, t in zip(preds, target_texts)]))
        results["alignment"].append({"aligned_pairs": k,
                                     "mean_cosine_to_plaintext": round(cos, 4),
                                     "linear_f1": round(f1, 4)})

    if out:
        path = Path(out).expanduser().resolve(); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
    return results
