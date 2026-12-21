# VaultRAG: measuring what privacy actually costs in a local ChromaDB retrieval stack

**Subtitle:** A privacy-first agentic retrieval vault for Yankee AI, with a measured breaking point instead of a privacy claim

**Team:** Ai player (Ahmed Ali, solo) — High School category
**Competition:** 6th World Championship in Data Science & AI, ISODS 2026/27 — Privacy-First Agentic AI with Yankee AI and Chroma DB
**Track:** Healthcare & Life Sciences
**Code repository:** [CODE REPOSITORY URL]
**Vector database and data:** [DATASET URL]
**Video:** [YOUTUBE URL]

---

## Abstract

Retrieval-augmented assistants are moving onto the user's own machine, and the promise is that sensitive documents never leave it. That promise is easy to make and rarely measured. This project builds a local ChromaDB vault for Yankee AI over a medical corpus, and then measures two things that are usually asserted: that no byte leaves the machine, and that the database file on disk does not hand back the documents it stores.

The system ingests 4,534 documents into 12,753 chunks, embeds them with BGE Small on CPU, and stores them in ChromaDB with cosine HNSW. Retrieval reaches Recall@10 of 0.786 (a floor worth stating: 86 of the 1,000 questions have a gold paragraph that produced no chunk, so Recall for those is capped below 1.0 by construction) and MRR@10 of 0.976 at 0.66 ms per query. A network audit hook records **zero external connections** across a full ingest-and-query cycle, with a positive control proving the instrument works.

The privacy measurement is the contribution. A plain ChromaDB vault leaks **26.6% of the content words** of a held-out document to an inversion attack trained only on public text. A per-vault orthogonal rotation, which preserves every cosine similarity and therefore costs **nothing** in retrieval quality, cuts that to **4.9%**. We then measure where the rotation fails: an attacker holding aligned plaintext/vector pairs recovers 6.7% with 5 pairs, 12.1% with 25, 20.3% with 100 and 24.9% with 250, approaching the unprotected baseline. Two further levers are tested and reported as negative results: additive noise buys no additional protection at any level that retrieval tolerates, and int8 quantization buys storage without buying privacy.

The claim we defend is therefore narrow: rotation raises the cost of inversion from "anyone with the public embedding model" to "someone holding a few hundred aligned pairs", and it does not survive an attacker who has them.

---

## 1. The problem

A clinic, a law office or a student with medical records wants a local assistant. The usual architecture is: documents are chunked, embedded, stored in a vector database, and a local LLM answers questions grounded in retrieved chunks. Two claims follow, and both are usually left unexamined.

**Claim 1: nothing leaves the machine.** This is testable and almost never tested. Model downloads, telemetry, update checks, embedding endpoints and "anonymous usage statistics" all reach the network, and a single outbound call with a document in the body breaks the whole premise.

**Claim 2: the database is safe at rest.** This one is usually false. Embeddings are not anonymous. Song and Raghunathan (2020) showed that a simple inversion model recovers a large fraction of the input text from a sentence embedding, and Morris et al. (2023) showed that iterative inversion can reconstruct near-exact text from dense retrievers. A ChromaDB file full of float32 vectors is, in this sense, a lossy but readable copy of the corpus.

Yankee AI is a good setting to test both claims, because it is genuinely local: it ships its own ChromaDB, runs GGUF or Ollama models, and works in guest mode with no account. It also exposes exactly the hooks this project needs: an external **Knowledge Library** endpoint (`POST /search`), a **raw Chroma archive import**, and **MCP connectors**.

## 2. What this project adds

1. **A measured privacy/utility frontier** for a real ChromaDB deployment, on CPU, with the utility cost of each protection mechanism stated in Recall@10 and MRR.
2. **A breaking-point curve** for the most attractive cheap protection (rotation), rather than a claim that it works.
3. **An egress audit with a positive control**, so "zero network calls" is evidence instead of a promise.
4. **Two integration paths that were read out of Yankee AI's own backend** rather than guessed: the exact `POST /search` contract and the raw-Chroma import format.

## 3. System

![pipeline](../figures/pipeline.png)

**Corpus.** PubMedQA (Jin et al., 2019) provides 1,000 expert-labelled questions, each shipped with the PubMed abstract paragraphs that answer it. Those paragraphs give gold labels for free: 3,348 unique paragraphs. To those we add 1,186 real PubMed abstracts retrieved from NCBI E-utilities (2019–2024, articles with abstracts) as **distractors**, so Recall@K measures retrieval and not lookup. Total: 4,534 documents, 12,753 chunks.

**Chunking.** Recursive sentence packing to a 50-word target with one sentence of overlap (mean 49.9 words, p95 75), with the strategy recorded per chunk so a query can be traced back to its paragraph. Three strategies were compared on a declared subset (120 questions, 40 distractor abstracts, same embedding model):

| strategy | chunks | words/chunk | Recall@10 | MRR@10 | NDCG@10 |
|---|---|---|---|---|---|
| fixed window, 60 words | 1,357 | 45.9 | 0.889 | 0.976 | 0.894 |
| **recursive, 60 words** | **1,082** | 50.0 | **0.897** | 0.973 | **0.895** |
| sentence per chunk | 1,636 | 22.5 | 0.799 | 0.965 | 0.816 |

Sentence-level chunking loses nine points of Recall@10 while producing 51% more vectors, because a single sentence rarely carries the claim the question is about. Recursive packing matches a fixed window on quality with 20% fewer vectors, which is why it is the default. The subset is small and the absolute numbers are higher than the full-corpus ones; the ordering is the result, not the level.

**Embedding.** FastEmbed ONNX, CPU only. The default is **BGE Small (en v1.5, 384-d)**, chosen because it is one of the three embedding models Yankee AI itself supports (`BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). This matters: a collection imported into Yankee AI is only queryable if its vectors came from the model the app will use for the query.

**Storage.** ChromaDB 1.5.9, `PersistentClient`, cosine HNSW, telemetry disabled. Collection name `vault`.

**Protection layer.** A per-vault random orthogonal matrix **R** derived from a passphrase (SHA-256 → seeded Gaussian → QR), applied as `v' = R v`. Because **R** is orthogonal, `⟨Rv_i, Rv_j⟩ = ⟨v_i, v_j⟩`, so every distance is preserved exactly: the transform is provably utility-neutral under cosine. Optional stages add Gaussian noise on the unit sphere (σ as a fraction of the vector norm) and per-vector int8 or sign-bit quantization.

**Serving.** Two paths, both local:

- `vaultrag/server.py` exposes `POST /search` with `{"query", "top_k"}` returning `[{"text", "score"}]`, the exact contract of Yankee AI's built-in demo server, which the app's `useLibrarySearch.ts` consumes. The service holds the key, rotates the query into the stored space, and answers.
- `vaultrag export` writes a raw ChromaDB directory plus a manifest naming the embedding model, which Yankee AI's **Collections → Import** reads directly. This path works without our service running, and without the key, which is exactly why it carries only the plain or quantized configurations.

## 4. Experimental setup

Everything runs on CPU with no GPU, no API key and no cloud call. Attacks are trained only on public text, never on the vault's key, and always evaluated on a **held-out slice** the attacker's inversion model never saw: 1,200 distractor chunks for training, 300 disjoint distractor chunks as targets. This is the realistic threat model — an attacker with the public embedding model and a public corpus, but without our data.

Three attacks:

1. **Dictionary attack** — no training: embed a pool of public sentences, take each stored vector's nearest neighbour, measure token overlap.
2. **Linear inversion** — ridge regression from the 384-d stored vector to a binary bag of 500 content words, trained on public text (Song & Raghunathan, 2020).
3. **Alignment attack** — the attacker also holds *k* aligned (plaintext, stored-vector) pairs, fits the linear map between them, applies it to the stored vault, and re-runs the inversion.

All privacy numbers are **token-level F1 against the true content words** of the target chunk, with stopwords removed.

## 5. Results

### 5.1 Retrieval quality and cost

| Configuration | Recall@10 | MRR@10 | NDCG@10 | Latency (ms) |
|---|---|---|---|---|
| plain | 0.773 | 0.965 | 0.802 | 0.41 |
| plain + int8 | 0.776 | 0.966 | 0.804 | 0.31 |
| plain + binary | 0.757 | 0.962 | 0.782 | 0.34 |
| **rotated** | **0.775** | **0.965** | **0.803** | 0.32 |
| rotated + int8 | 0.776 | 0.970 | 0.805 | 0.41 |
| rotated + binary | 0.727 | 0.943 | 0.747 | 0.36 |
| rotated + σ=0.02 | 0.761 | 0.964 | 0.788 | 0.36 |
| rotated + σ=0.05 | 0.618 | 0.877 | 0.649 | 0.40 |

*(200-query frontier slice; the full 1,000-query baseline is Recall@10 0.786, MRR@10 0.976, NDCG@10 0.812, 0.66 ms, 59.5 MB on disk.)*

### 5.2 What the vault leaks

| Configuration | Linear inversion F1 | Dictionary F1 |
|---|---|---|
| plain | **0.266** | 0.276 |
| plain + int8 | 0.266 | 0.276 |
| plain + binary | 0.217 | 0.264 |
| rotated | **0.049** | 0.026 |
| rotated + int8 | 0.049 | 0.026 |
| rotated + binary | 0.051 | 0.028 |
| rotated + σ=0.005 … 0.05 | 0.047–0.048 | 0.024–0.026 |

![frontier](../figures/frontier.png)

Three findings, each of which contradicts a plausible assumption:

- **Rotation is free.** Retrieval is statistically identical (0.775 vs 0.773) because the transform is an isometry, and leakage falls by 82%. There is no trade-off to make here.
- **Noise does not help at any usable level.** Between σ=0.005 and σ=0.05 recovery stays at 0.047–0.048, i.e. indistinguishable from rotation alone, while Recall@10 falls from 0.774 to 0.618. Additive isotropic noise is the wrong lever at this scale, and we report it as a negative result instead of selecting the one σ that looks good.
- **Quantization buys storage, not privacy.** int8 leaves inversion unchanged on the plain vault (0.266 → 0.266) while costing nothing in quality; binary costs 2 points of Recall@10 and only 5 points of leakage.

### 5.3 Does the result depend on the embedding model?

Yankee AI ships three embedders, so the same corpus, chunking and attack were run against each (300 questions, 600 distractor abstracts, 6,568 chunks, CPU):

| embedder | dim | Recall@10 | MRR@10 | plain | rotation protected | worst rotated variant |
|---|---|---|---|---|---|---|
| BGE Base | 768 | 0.853 | 0.983 | 0.291 | 0.042 | 0.061 |
| BGE Small | 384 | 0.796 | 0.968 | 0.279 | 0.037 | 0.047 |
| Multilingual MiniLM | 384 | 0.686 | 0.933 | 0.277 | 0.078 | 0.089 |

BGE Base retrieves best and the multilingual model is clearly the weakest on English text, but the privacy result barely moves: every embedder leaks about 0.28 of the text when the vault is plain and under 0.09 when it is rotated. The multilingual model is the weakest case for the protection (3.6x drop rather than 6.9x), and it is reported as such rather than left out.

### 5.4 Where the rotation breaks

![alignment](../figures/alignment.png)

| aligned pairs held by attacker | 0 | 5 | 10 | 25 | 50 | 100 | 250 | plain baseline |
|---|---|---|---|---|---|---|---|---|
| mean cosine to plaintext vector | −0.02 | 0.74 | 0.77 | 0.82 | 0.86 | 0.90 | 0.97 | 1.00 |
| tokens recovered (F1) | 0.049 | 0.067 | 0.082 | 0.121 | 0.166 | 0.203 | 0.249 | 0.266 |

A few aligned pairs already recover most of the *direction* (cosine 0.74 at k=5, largely because sentence embeddings share a dominant mean direction), but recovering the *text* needs more: at k=100 the attacker is at 20.3% and at k=250 at 24.9%, essentially the unprotected baseline. The honest reading is that rotation removes the *free* attack, not the information. It stops anyone holding the public embedder and the vault file; it buys nothing against an attacker who has a few hundred aligned pairs. Across the three embedders the same holds: at 250 pairs recovery reaches 0.275, 0.268 and 0.260 respectively, with mean cosine 0.96 to 0.99 to the true plaintext vector.

A black-box word-substitution attack, which needs to score candidates in the same space the vectors live in, recovers only 0.061, 0.024 and 0.066 from the plain vaults and cannot be applied to a rotated one at all. We report that as a negative result: it does not support the protection, it just shows the trained probe is the attack that matters.

### 5.5 Index behaviour

![hnsw](../figures/hnsw.png)

| M | ef_construction | ef_search | build (s) | latency (ms) | recall@10 vs exact |
|---|---|---|---|---|---|
| 8 | 100 | 10–200 | 3.6 | 0.28–0.53 | 0.995 |
| 8 | 200 | 10–200 | 5.4 | 0.25–0.32 | 0.997 |
| 16 | 100 | 10–200 | 3.6 | 0.33–0.38 | 1.000 |
| 32 | 200 | 10–200 | 5.4 | 0.40–0.61 | 1.000 |

At 12,753 vectors the graph is exact from M=16 upward, so tuning here buys latency and memory rather than accuracy — an honest finding about scale, and the reason the writeup does not claim an HNSW contribution.

### 5.6 Egress

| Run | External connections | Instrument |
|---|---|---|
| positive control (one HTTPS GET) | 3 (URL open, DNS, TCP connect) | `sys.addaudithook` |
| full ingest + query cycle | **0** | same |

The positive control is what makes the second row meaningful: the hook demonstrably catches an outbound call, so a clean run is a measurement rather than an absence of instrumentation.

## 6. Integration with Yankee AI

The contract was read out of the app's own backend, not inferred:

- **Knowledge Library**: `POST /search` with `{"query", "top_k"}` → JSON array of `{"text", "score"}`.
- **Import**: a standalone ChromaDB directory (`chroma.sqlite3`); the importer reads the collection with the most rows and re-adds the rows into its own collection, so the embedding model must match. The manifest written by `vaultrag export` names it.
- **MCP**: custom stdio or HTTP servers can be registered, which is the path for an agent that decides on its own when to query the vault.

The demo runs entirely in guest mode with a local model: no account, no key, no network.

## 7. Limitations

- The corpus is public so the work is reproducible. The privacy properties measured are properties of the storage and retrieval path, not of this corpus; the attack evaluation is on held-out documents, but a private corpus would be the stronger setting and we do not claim otherwise.
- The inversion attack is a trained linear probe, a nearest-neighbour dictionary baseline and a black-box word-substitution attack, not iterative LLM-guided inversion. Iterative inversion would likely recover more from the **plain** vault, which makes our baseline conservative; it would not obviously help against a rotated vault without aligned pairs, but we have not measured that.
- 12,753 vectors is small for a vector-database study; HNSW results should be read as a statement about this scale.
- Rotation is obfuscation, not cryptography. We measure its breaking point rather than asserting a security property, and the alignment curve is the evidence for that framing.
- One machine, one corpus. Cross-model transfer is measured for the three embedders Yankee AI supports, on a declared 300-question subset; cross-corpus transfer is untested.

## 8. Reproducing

```bash
make data corpus index vectors   # corpus + embeddings (the only slow step)
make all                          # baseline, attacks, HNSW sweep, export, audit
python scripts/make_figures.py    # every figure in this report
```

Every number in this report is written to `results/*.json` by the script that produced it. Nothing is typed by hand.

## References

1. Jin, Q. et al. *PubMedQA: A Dataset for Biomedical Research Question Answering.* EMNLP 2019.
2. Song, C. & Raghunathan, A. *Information Leakage in Embedding Models.* CCS 2020.
3. Morris, J. et al. *Text Embeddings Reveal (Almost) As Much As Text.* EMNLP 2023.
4. Malkov, Y. & Yashunin, D. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 2018.
5. ChromaDB documentation, v1.5.x.
6. YankeeAI Desktop v1.0.5 user guide and application backend (ISODS), December 2026.
