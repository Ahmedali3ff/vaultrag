# VaultRAG biomedical retrieval corpus

A retrieval benchmark built from public biomedical literature, plus the ChromaDB
vectors produced from it, released as the data artefact of the VaultRAG entry to
the 6th World Championship in Data Science & AI (ISODS, 2026/27).

It is not a medical resource and it is not patient data. It exists so that a
retrieval and privacy study can be reproduced exactly.

## What it is

- **1,000 questions** with gold evidence paragraphs, taken from PubMedQA.
- **3,348 gold paragraphs**, the abstract text PubMedQA ships with each question; 3,236 of them produce at least one chunk.
- **1,186 distractor abstracts** from PubMed, which answer none of the questions.
- **4,534 documents** in the corpus, 4,422 of which produce at least one chunk, giving **12,753 chunks** of about 50 words.
- **12,753 vectors** of 384 dimensions, embedded with `BAAI/bge-small-en-v1.5`.

The task: given a question, retrieve the paragraphs that answer it from a pool
that mostly does not. The gold labels come from PubMedQA's own annotation, so
nobody re-annotated anything and no label was inferred from retrieval results.

## Provenance

### Gold-labelled material: PubMedQA

| | |
|---|---|
| Source | `https://github.com/pubmedqa/pubmedqa`, file `data/ori_pqal.json` |
| Paper | Jin, Q. et al. *PubMedQA: A Dataset for Biomedical Research Question Answering.* EMNLP 2019 |
| Licence | MIT (Copyright (c) 2019 pubmedqa) |
| Retrieved | 2026-12-21 |
| Size used | all 1,000 labelled questions |

Each question carries the PubMed abstract paragraphs that support its answer,
which is what makes a gold-labelled retrieval set possible without new
annotation. We deduplicate identical paragraphs across questions by SHA-1 of the
text, which leaves 3,348 unique paragraphs.

### Distractor material: PubMed abstracts via NCBI E-utilities

| | |
|---|---|
| Source | `https://eutils.ncbi.nlm.nih.gov/entrez/eutils` (esearch + efetch) |
| Terms | National Library of Medicine Terms and Conditions: acknowledge NLM as the source, do not imply endorsement, state that redistributed data may not be the most current version |
| Retrieved | 2026-12-21 |
| Requested | 2,500 records, of which 1,200 were kept and 1,186 passed filtering |
| Query | `(hasabstract[text] AND english[lang] AND ("2019/01/01"[PDAT] : "2024/12/31"[PDAT]) AND ("randomized controlled trial"[pt] OR "review"[pt] OR "clinical trial"[pt] OR "observational study"[pt]))`, sorted by relevance |

These abstracts are **not** answers to any question in the set. They exist so
Recall@K measures retrieval rather than lookup: without them the corpus is small
enough that a plausible retriever scores near perfectly.

Filtering applied to the distractors: at least 20 words of text, and not an exact
duplicate (by text hash) of a gold paragraph.

**Acknowledgement, as the NLM terms require:** courtesy of the U.S. National
Library of Medicine. This dataset is a static snapshot and does not reflect the
most current or accurate data available from NLM.

### Derived material

The embeddings were produced with `BAAI/bge-small-en-v1.5` through FastEmbed
(ONNX, CPU). The vectors are deterministic for a given runtime version but may
differ in the last decimal across ONNX versions; the retrieval metrics in
`results/` were measured with the runtime pinned in the repository.

## Split: gold versus distractor

Two disjoint roles, which is what keeps the benchmark honest:

| Role | Documents with chunks | Chunks | Labelled |
|---|---|---|---|
| Gold evidence (PubMedQA) | 3,236 of 3,348 | 5,682 | yes, by PubMedQA |
| Distractor (PubMed) | 1,186 | 7,071 | no, and they answer nothing |

Every `doc_id` beginning with `x` is a distractor. Every other `doc_id` is a gold
paragraph. A query's `gold_doc_ids` never contain a distractor id, which is
checked by the test suite.

## Files

| File | Schema | Purpose |
|---|---|---|
| `ori_pqal.json` | `{qid: {QUESTION, CONTEXTS[], LABELS[], MESHES[], YEAR, reasoning_required_pred, reasoning_free_pred, final_decision, LONG_ANSWER}}` | PubMedQA verbatim, the source of questions and gold paragraphs |
| `pubmed_distractors_1200.json` | `[{pmid, title, text}]` | the distractor abstracts, verbatim from PubMed |
| `chunks.jsonl` | one object per line: `{chunk_id, doc_id, index, text, n_words}` | the retrieval unit; `chunk_id` is `<doc_id>_c<NNN>` |
| `queries.jsonl` | one object per line: `{qid, question, gold_doc_ids[]}` | the evaluation set, with labels |
| `stats.json` | `{n_questions, n_docs, n_chunks, words_per_chunk_mean, words_per_chunk_p95, chunks_per_doc_mean}` | corpus summary |
| `results/*.json` | per-experiment | every number quoted in the writeup |
| `manifest.json` | provenance and the embedding contract | what a consumer needs to match vectors to a model |

The vector database is a separate archive, `vaultrag_chroma_bge_small.zip`:

| | |
|---|---|
| Format | ChromaDB persistent directory (`chroma.sqlite3` + segment files) |
| Collection | `vault` |
| Vectors | 12,753 x 384, cosine |
| Metadata per chunk | `doc_id`, `chunk_index`, `n_words` |
| Documents | the chunk text itself |

## How it was built

In this order, each step deterministic given the previous:

1. `vaultrag fetch` — download `ori_pqal.json` and query E-utilities for the distractors, caching both under `data/raw/`.
2. `vaultrag corpus` — deduplicate gold paragraphs by text hash, append the distractors, chunk recursively to a 50-word target with one sentence of overlap, and write `chunks.jsonl`, `queries.jsonl`, `stats.json`.
3. `vaultrag index` — embed every chunk with BGE Small (ONNX, CPU) and write a ChromaDB collection with cosine HNSW.
4. `vaultrag vectors` — cache the base embeddings as npz so the privacy experiments do not re-embed.
5. `vaultrag reproduce` — retrieval metrics, the protection frontier, the inversion attacks, the HNSW sweep and the egress audit.

To rebuild from nothing:

```bash
pip install -e .
vaultrag fetch && vaultrag corpus && vaultrag index && vaultrag reproduce
```

One wrinkle for anyone comparing a fresh build against the release: document and
chunk ids are a ten-hex prefix of the text hash, and the `v1.0.0` archive was
built before that hash changed from sha1 to sha256. A rebuild therefore produces
different ids for identical content, with identical chunk boundaries, identical
counts and identical metrics. Nothing in the results depends on the id values,
but the released vector archive carries the old ids: after `vaultrag corpus` on a
fresh build, run `vaultrag vectors` before evaluating, or the cached vectors will
not line up with the new chunk ids and every query will score zero.

## Licence

- **This derived work** (chunking, splits, vectors, results): CC-BY-4.0, matching
  the competition's winner-licence requirement.
- **Upstream obligations that travel with it:** the PubMedQA MIT notice must be
  retained; the NLM acknowledgement must be retained; neither NLM nor the
  PubMedQA authors endorse this work.

## What it must not be used for

- **Not clinical.** Nothing here is validated for diagnosis, treatment or any
  decision about a patient.
- **Not patient data.** No real individual's record is present. It is published
  literature, and the privacy results in the writeup are properties of the
  storage and retrieval path, not of this corpus.
- **Not a privacy guarantee.** The vectors are the *unprotected* ones, so the
  archive can be opened and queried by any Chroma client. Do not treat it as an
  example of a protected store.
- **Not evidence.** The distractor abstracts answer none of the questions; citing
  them as support for a claim would be a misuse of the split.

## Limitations

- English only, and the distractor pool is restricted to 2019–2024 publications
  with an abstract, which biases the negative class toward recent review and
  trial literature.
- PubMedQA's labels come from its own annotation process; this dataset inherits
  whatever bias that carries.
- Distractors are deduplicated against gold paragraphs by exact text hash only.
  Near-duplicate text, and abstracts that PubMedQA also used, can remain.
- 4,534 documents is small. Retrieval metrics on this set should not be read as
  an estimate of performance on a hospital corpus.
- The chunking is a 50-word recursive window. Different chunking changes both the
  chunk count and the retrieval numbers; the comparison is in `results/chunking.json`.
- **86 of the 1,000 questions have at least one gold paragraph that produced no
  chunk**, because 112 gold paragraphs fall under the 8-word minimum chunk length.
  For those questions Recall@K is capped below 1.0 by construction, which is part
  of why the measured Recall@10 is 0.786 rather than higher. Anyone reusing this
  benchmark should keep that floor in mind when comparing against other work.
