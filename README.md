# VaultRAG

A local, key-holding ChromaDB vault for [Yankee AI](https://github.com/isods/yankeeai), and a measured answer to one question:

> If a retrieval-augmented assistant has to keep sensitive documents on the user's own machine, what does privacy actually cost, and what does it actually buy?

Entry for the **6th World Championship in Data Science & AI (ISODS, 2026/27)** — *Privacy-First Agentic AI with Yankee AI and Chroma DB*. Track: **Healthcare & Life Sciences**.

![pipeline](figures/pipeline.png)

## What it does

1. Ingests a medical corpus into **ChromaDB** (cosine HNSW, local, no server).
2. Embeds with **BGE Small**, one of the three embedding models Yankee AI ships, so an exported collection is directly queryable inside the app.
3. Optionally **protects the stored vectors** (per-vault rotation, optional noise and quantization) so the database file on its own does not hand back the text.
4. Serves retrieval to Yankee AI two ways: a **`POST /search` Knowledge Library service** that holds the key, or a **raw Chroma archive** the app imports with no glue code.
5. **Measures everything**: retrieval quality, the text an inversion attack recovers, query latency, index size, and whether a single byte left the machine.

## Results (measured, not estimated)

Corpus: 4,534 documents (3,348 PubMedQA gold paragraphs + 1,186 PubMed abstracts as distractors), 12,753 chunks, 384-dim, CPU only.

Baseline on all 1,000 questions: **Recall@10 0.786, MRR@10 0.976, NDCG@10 0.812, 0.66 ms per query, 59.5 MB on disk.** The frontier below uses a 200-question slice for speed, which is why its absolute numbers are a point lower.

HNSW at this size is exact from M=16 upward (recall@10 1.000 against brute force), so index tuning here buys latency and memory, not accuracy.

| Configuration | Recall@10 | MRR@10 | Text recovered by inversion (token F1) |
|---|---|---|---|
| plain ChromaDB | 0.773 | 0.965 | **0.266** |
| plain + int8 | 0.776 | 0.966 | 0.266 |
| plain + binary | 0.757 | 0.962 | 0.217 |
| **rotated (key in service)** | **0.775** | **0.965** | **0.049** |
| rotated + int8 | 0.776 | 0.970 | 0.049 |
| rotated + binary | 0.727 | 0.943 | 0.051 |
| rotated + noise σ=0.02 | 0.761 | 0.964 | 0.048 |
| rotated + noise σ=0.05 | 0.618 | 0.877 | 0.047 |

Chunking, measured on a 120-question subset with the same embedder:

| strategy | chunks | words/chunk | Recall@10 |
|---|---|---|---|
| fixed 60 words | 1,357 | 45.9 | 0.889 |
| **recursive 60 words** | **1,082** | 50.0 | **0.897** |
| sentence per chunk | 1,636 | 22.5 | 0.799 |

Sentence-level chunking costs nine points of Recall@10 and produces 51% more vectors. Recursive packing is the default.

**The rotation is free.** It preserves every dot product, so retrieval is unchanged (0.775 vs 0.773) while the text an attacker recovers drops by 82% (0.266 → 0.049).

**Noise is not.** At every σ that stays inside the noise floor of retrieval it adds no measurable protection, and by σ=0.05 it has cost 15 points of Recall@10. Reported as a negative result rather than tuned away.

**Quantization buys size, not privacy.** int8 alone leaves leakage unchanged.

**And here is where the rotation breaks.** An attacker who obtains aligned (plaintext, stored-vector) pairs can fit the linear map and undo it:

| aligned pairs | 0 | 5 | 10 | 25 | 50 | 100 | 250 | plain |
|---|---|---|---|---|---|---|---|---|
| tokens recovered (F1) | 0.049 | 0.067 | 0.082 | 0.121 | 0.166 | 0.203 | 0.249 | 0.266 |

![alignment](figures/alignment.png)

So the claim this project makes is deliberately narrow: **rotation raises the cost of inversion from "anyone with the public embedding model" to "someone holding a few hundred aligned pairs", and it does not survive an attacker who has them.** It is obfuscation with a measured breaking point, not cryptography, and the writeup says so in those words.

**Nothing leaves the machine.** An audit hook records every socket connect, DNS lookup and URL open during a full ingest-and-query cycle: **0 external connections**. The same hook catches 3 events on a positive control, so a clean run means something.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make data      # PubMedQA + 2,500 PubMed abstracts (cached to data/raw)
make corpus    # chunk + golden set
make index     # embed + build ChromaDB  (the only slow step)
make all       # baseline, attacks, HNSW sweep, export, egress audit
```

Serve it to Yankee AI:

```bash
python vaultrag/server.py --db data/db/bge_small_recursive --port 8765
# Yankee AI -> Bookshelf icon -> Add Library
#   Name:     VaultRAG
#   Endpoint: http://127.0.0.1:8765/search
```

The endpoint contract is not guessed. It is taken from Yankee AI's own demo server: `POST /search` with `{"query": ..., "top_k": ...}` returns a JSON array of `{"text": ..., "score": ...}`.

## Layout

```
vaultrag/
  corpus.py    PubMedQA + PubMed -> documents, chunks, golden set
  embed.py     FastEmbed ONNX wrapper, pinned to Yankee AI's three models
  index.py     ChromaDB build/query, HNSW parameters
  privacy.py   rotation, noise, int8/binary quantization
  attacks.py   dictionary, linear-inversion and alignment attacks
  server.py    POST /search service for Yankee AI Knowledge Libraries
  audit.py     network egress audit with a positive control
scripts/       one file per experiment, all resumable
results/       every number in the writeup, as JSON
figures/       generated by scripts/make_figures.py
writeup/       the research report
```

## Honest limitations

- The corpus is public so judges can reproduce it. The privacy measurements are properties of the **storage and retrieval path**, not of the corpus: they are made on a held-out slice the attacker's model never saw.
- 12,753 vectors is a small vault. At this size HNSW is exact at M=16 and above (see `results/hnsw_sweep.json`), so the index tuning here is about latency and memory, not accuracy.
- The inversion attack is a linear probe plus a nearest-neighbour baseline, not an iterative LLM-guided inversion. Stronger attacks exist and would likely recover more from the plain vault; that makes the *plain* number conservative, not the protected one optimistic.
- No claim is made that rotation is cryptographic. The alignment curve exists to show exactly how much it is worth.

## License

MIT.
