VaultRAG: measuring what privacy actually costs in a local ChromaDB vault

A privacy-first agentic retrieval system for Yankee AI, with a measured breaking point instead of a privacy claim

**Track:** Healthcare & Life Sciences
**Team:** Ai player (Ahmed Ali, solo) — high school category
**Project site:** https://ahmedali3ff.github.io/vaultrag/
**Code repository:** https://github.com/Ahmedali3ff/vaultrag
**Vector database and data:** https://github.com/Ahmedali3ff/vaultrag/releases/tag/v1.0.0
**Video:** https://youtu.be/EKrXyKL8WGc
**Cover image:** attached in the Media Gallery

---

## The claim this project tests

Every privacy-first assistant promises that your documents never leave your machine. Two claims hide inside that sentence, and both are usually asserted rather than measured:

1. **Nothing leaves the machine.** Testable, and almost never tested. One telemetry ping with a document in the body breaks the whole premise.
2. **The file on disk is not the documents.** Usually false. An embedding is not anonymous; it is a lossy copy of the text, and it can be inverted. Song and Raghunathan (2020) recovered a large fraction of input text from a single sentence embedding, and Morris et al. (2023) reconstructed near-exact text from dense retrievers.

VaultRAG builds a real local retrieval system for Yankee AI on ChromaDB, then attacks its own database to find out what it actually leaks, and reports the number where the protection stops working.

The readable version of this write-up, with the figures and the video, is at https://ahmedali3ff.github.io/vaultrag/. The code and the data archive are at https://github.com/Ahmedali3ff/vaultrag.

## What was built

A pipeline, a vault, and two ways for Yankee AI to reach it:

- **Corpus:** PubMedQA gives 1,000 expert-labelled medical questions with the abstract paragraphs that answer them, which are free gold labels: 3,348 unique paragraphs. To those we add 1,186 real PubMed abstracts pulled from NCBI E-utilities as **distractors**, so Recall@K measures retrieval rather than lookup. Total 4,534 documents, 12,753 chunks at about 50 words each.
- **Embedding:** BGE Small (en v1.5, 384-d) through FastEmbed ONNX, CPU only. Chosen deliberately: it is one of the three embedding models Yankee AI itself ships, so an exported collection is immediately queryable inside the app.
- **Storage:** ChromaDB 1.5.9, `PersistentClient`, cosine HNSW, telemetry disabled.
- **Protection:** a per-vault random orthogonal matrix derived from a passphrase. Because it is orthogonal, every cosine similarity is preserved exactly, so the transform costs **nothing** in retrieval quality and its entire effect is on the attacker. Optional Gaussian noise and int8 / binary quantization sit on top.
- **Integration, both paths read out of the app rather than guessed:** a `POST /search` service that holds the key (Yankee AI's Knowledge Library contract, `{"query","top_k"}` in, a JSON array of `{"text","score"}` out) and a raw ChromaDB archive that Yankee AI's Collections > Import opens directly. An MCP connector exposes the vault as an agent tool, so the model decides when to look something up.

## Results

Retrieval on 1,000 questions: **Recall@10 0.786, MRR@10 0.976, NDCG@10 0.812, 0.66 ms per query, 59.5 MB on disk**, CPU only. One floor to read that number against: 86 of the 1,000 questions have a gold paragraph that produced no chunk, because it falls under the 8-word minimum, so Recall@K for those is capped below 1.0 by construction.

Chunking, measured on a declared 120-question subset with the same embedder:

| strategy | chunks | words/chunk | Recall@10 |
|---|---|---|---|
| fixed window, 60 words | 1,357 | 45.9 | 0.889 |
| **recursive, 60 words** | **1,082** | 50.0 | **0.897** |
| sentence per chunk | 1,636 | 22.5 | 0.799 |

Sentence-level chunking loses nine points of Recall@10 while producing 51% more vectors, because a single sentence rarely carries the claim the question is about. Recursive packing matches a fixed window with 20% fewer vectors.

### What the vault leaks

Attacks are trained only on public text, never on the vault's key, and always evaluated on a held-out slice the inversion model never saw: 1,200 distractor chunks for training, 300 disjoint chunks as targets.

| configuration | Recall@10 | MRR@10 | text recovered by linear inversion (token F1) |
|---|---|---|---|
| plain ChromaDB | 0.773 | 0.965 | **0.266** |
| plain + int8 | 0.776 | 0.966 | 0.266 |
| plain + binary | 0.757 | 0.962 | 0.217 |
| **rotated** | **0.775** | **0.965** | **0.049** |
| rotated + int8 | 0.776 | 0.970 | 0.049 |
| rotated + binary | 0.727 | 0.943 | 0.051 |
| rotated + noise σ=0.02 | 0.761 | 0.964 | 0.048 |
| rotated + noise σ=0.05 | 0.618 | 0.877 | 0.047 |

Three findings, each contradicting a plausible assumption:

- **The rotation is free.** Retrieval is statistically identical (0.775 against 0.773) because the transform is an isometry, while the text an attacker recovers drops by 82%, from 26.6% to 4.9%.
- **Noise does not help at any usable level.** Between σ=0.005 and σ=0.05, recovery stays at 0.047–0.048, indistinguishable from rotation alone, while Recall@10 falls from 0.774 to 0.618. Additive isotropic noise is the wrong lever at this scale. It is reported as a negative result rather than tuned away.
- **Quantization buys storage, not privacy.** int8 leaves inversion unchanged on the plain vault (0.266 to 0.266) while costing nothing in quality; binary costs two points of recall and only five points of leakage.

### Does the result depend on the embedding model?

Yankee AI ships three embedders, so the same corpus, chunking and attack were run against each (300 questions, 600 distractor abstracts, 6,568 chunks, CPU):

| embedder | dim | Recall@10 | MRR@10 | plain | rotation protected | worst rotated variant |
|---|---|---|---|---|---|---|
| BGE Base | 768 | 0.853 | 0.983 | 0.291 | 0.042 | 0.061 |
| BGE Small | 384 | 0.796 | 0.968 | 0.279 | 0.037 | 0.047 |
| Multilingual MiniLM | 384 | 0.686 | 0.933 | 0.277 | 0.078 | 0.089 |

BGE Base retrieves best and the multilingual model is clearly the weakest on English text, but the privacy result barely moves: every embedder leaks about 0.28 of the text when the vault is plain and under 0.09 when it is rotated. The multilingual model is the weakest case for the protection (3.6x drop rather than 6.9x), and it is reported as such rather than left out.

### Where the rotation breaks

This is the contribution. Rotation is obfuscation, not cryptography, so the honest question is how much it costs an attacker. Give the attacker aligned pairs (a document and its stored vector), let them fit the linear map, and re-run the inversion on held-out documents:

| aligned pairs held | 0 | 5 | 10 | 25 | 50 | 100 | 250 | plain baseline |
|---|---|---|---|---|---|---|---|---|
| mean cosine to plaintext vector | −0.02 | 0.74 | 0.77 | 0.82 | 0.86 | 0.90 | 0.97 | 1.00 |
| **tokens recovered (F1)** | 0.049 | 0.067 | 0.082 | 0.121 | 0.166 | 0.203 | 0.249 | **0.266** |

A few pairs recover most of the *direction*, largely because sentence embeddings share a dominant mean component, but recovering the *text* needs more: at 100 pairs the attacker is at 20.3%, and at 250 pairs at 24.9%, which is the unprotected baseline.

The honest reading is that rotation removes the *free* attack, not the information. It stops anyone holding the public embedder and the vault file; it buys nothing against an attacker who has a few hundred aligned pairs. Across the three embedders the same holds: at 250 pairs recovery reaches 0.275, 0.268 and 0.260 respectively, with mean cosine 0.96 to 0.99 to the true plaintext vector.

A black-box word-substitution attack, which needs to score candidates in the same space the vectors live in, recovers only 0.061, 0.024 and 0.066 from the plain vaults and cannot be applied to a rotated one at all. We report that as a negative result: it does not support the protection, it just shows the trained probe is the attack that matters.

So the claim is deliberately narrow, and it is the claim the video makes: **rotation raises the cost of inversion from "anyone with the public embedding model" to "someone holding a few hundred aligned pairs", and it does not survive an attacker who has them.**

### Index behaviour

| M | ef_construction | ef_search | build (s) | latency (ms) | recall@10 vs exact |
|---|---|---|---|---|---|
| 8 | 100 | 10–200 | 3.6 | 0.28–0.53 | 0.995 |
| 16 | 100 | 10–200 | 3.6 | 0.33–0.38 | 1.000 |
| 32 | 200 | 10–200 | 5.4 | 0.40–0.61 | 1.000 |

At 12,753 vectors the graph is exact from M=16 upward, so tuning buys latency and memory rather than accuracy. That is a statement about this scale, and the writeup does not claim an HNSW contribution beyond it.

### Nothing leaves the machine

An audit hook records every socket connect, DNS lookup and URL open during a full ingest-and-query cycle.

| run | external connections |
|---|---|
| positive control (one real HTTPS request) | 3 (URL open, DNS, TCP connect) |
| full ingest + query cycle | **0** |

The positive control is what makes the second row evidence rather than an absence of instrumentation: the hook demonstrably catches an outbound call.

## Why this matters in a clinical setting

The corpus is public so the work is reproducible, but the deployment it describes is not hypothetical: a clinic that wants a local assistant over its own notes, on hardware it already owns, with no cloud contract and no data-processing agreement to negotiate. VaultRAG shows what that system costs to run (a 59 MB index, sub-millisecond retrieval on CPU) and what the cheap protection actually buys, in a number a risk officer can argue with instead of a promise they have to take on trust.

## How this submission meets the requirements

- **Kaggle Writeup:** this document, with the track selected.
- **Public video, 10 minutes or less, in two parts:** 6 minutes 11 seconds. Part 1 covers the vector database (data sources, chunking, embedding selection, indexing, protection, measurements). Part 2 shows the integration working: the `POST /search` service answering three real questions, an MCP tool call, and the Chroma archive importing into a fresh client. It says plainly that it shows the interface Yankee AI calls rather than the app's window, because the app is Windows-only and was not available to record.
- **Public code repository:** the full pipeline, the protection layer, the attacks, the service, the MCP connector, and one command per experiment. Every number in this writeup is written to `results/*.json` by the script that produced it.
- **Vector database and data:** the original data, chunks, golden set, all result files, and the raw ChromaDB archive that Yankee AI imports, which contains the 12,753 vectors themselves.
- **Cover image:** in the Media Gallery, along with the architecture diagram and the three result figures.

## Limitations, stated plainly

- The inversion attack is a trained linear probe, a nearest-neighbour dictionary baseline and a black-box word-substitution attack, not iterative LLM-guided inversion. Stronger attacks exist and would likely recover more from the **plain** vault, which makes our baseline conservative; we have not measured whether they help against a rotated vault without aligned pairs.
- 12,753 vectors is small for a vector-database study. The HNSW results are about this scale.
- One machine, one corpus. Cross-model transfer is measured for the three embedders Yankee AI supports, on a declared 300-question subset; cross-corpus transfer is untested.
- The protection is obfuscation with a measured breaking point, not a security guarantee, and the alignment curve is the evidence for that framing.

## Reproducing

```bash
make data corpus index vectors   # corpus and embeddings (the only slow step)
make all                          # baseline, attacks, HNSW sweep, export, egress audit
python scripts/make_figures.py    # every figure in this report
```

## References

1. Jin, Q. et al. *PubMedQA: A Dataset for Biomedical Research Question Answering.* EMNLP 2019.
2. Song, C. & Raghunathan, A. *Information Leakage in Embedding Models.* CCS 2020.
3. Morris, J. et al. *Text Embeddings Reveal (Almost) As Much As Text.* EMNLP 2023.
4. Malkov, Y. & Yashunin, D. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 2018.
5. ChromaDB documentation, v1.5.x.
6. YankeeAI Desktop v1.0.5 user guide and application backend (ISODS), December 2026.
