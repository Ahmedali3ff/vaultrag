# VaultRAG v1.0.0

The dataset and vector database for the VaultRAG entry to the 6th World
Championship in Data Science & AI (ISODS, 2026/27).

**Read [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) first.** It carries the full
provenance: exact source URLs, retrieval dates, upstream licences and the
obligations that travel with them, the gold/distractor split, per-file schemas,
build order, reproduction commands, prohibited uses and limitations.

## Assets

| Asset | Size | What it is |
|---|---|---|
| `vaultrag_chroma_bge_small.zip` | 36.0 MB | the raw ChromaDB archive: one collection, 12,753 vectors of 384 dimensions, cosine, metadata per chunk |
| `vaultrag_dataset.zip` | 2.7 MB | PubMedQA, the distractor abstracts, the chunks, the golden set, and every result file behind the writeup |

## Corpus, exactly

- **1,000** questions with gold evidence paragraphs (PubMedQA, MIT).
- **3,348** unique gold paragraphs, of which **3,236** produce at least one chunk.
- **1,186** distractor abstracts retrieved from PubMed via NCBI E-utilities on
  2026-12-21, which answer none of the questions.
- **4,534** documents in the corpus, **4,422** of which produce a chunk.
- **12,753** chunks at about 50 words each: 5,682 from gold paragraphs, 7,071 from
  distractors.
- **12,753** vectors of 384 dimensions, `BAAI/bge-small-en-v1.5`, cosine.

Two numbers worth stating plainly, because they bound the retrieval result:

- **86 of the 1,000 questions have at least one gold paragraph that produced no
  chunk**, because 112 gold paragraphs fall under the 8-word minimum chunk
  length. For those questions Recall@K is capped below 1.0 by construction. This
  is part of why Recall@10 is 0.786 rather than higher.
- The distractor pool is restricted to 2019-2024 publications that have an
  abstract, so the negative class is biased toward recent review and trial
  literature.

## Using the archive

```python
import chromadb
from chromadb.config import Settings

client = chromadb.PersistentClient(path="vaultrag_chroma", settings=Settings(anonymized_telemetry=False))
collection = client.get_collection("vault")
print(collection.count())   # 12753
```

In Yankee AI: **My Files → Collections → Import**, then select **BGE Small
(English)** as the embedding model. The vectors were built with it; another model
returns nonsense.

## Reproduction

```bash
pip install -e .
vaultrag fetch && vaultrag corpus && vaultrag index && vaultrag reproduce
```

Every number quoted above is produced by a script and written to `results/*.json`.

## Licence

The derived work (chunking, splits, vectors, results) is CC-BY-4.0. Upstream
obligations travel with it: the PubMedQA MIT notice, and the NLM acknowledgement
("Courtesy of the U.S. National Library of Medicine", no endorsement implied, not
the most current version of the data).
