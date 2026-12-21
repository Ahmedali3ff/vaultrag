# VaultRAG

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/banner.png">
  <img alt="VaultRAG: a local, key-holding ChromaDB vault for Yankee AI. A key-holding vault for Yankee AI: Recall@10 0.775 protected against 0.773 plain, 4.9% of a document's text recovered against 26.6% unprotected, 0 external connections." src="figures/banner.gif">
</picture>

![License: MIT](https://img.shields.io/badge/license-MIT-0f766e) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0f766e) ![ChromaDB](https://img.shields.io/badge/index-ChromaDB%20cosine%20HNSW-0f766e) ![Models](https://img.shields.io/badge/embedders-3%20tested-0f766e) ![Tests](https://img.shields.io/badge/tests-58%20passing-0f766e) ![Egress](https://img.shields.io/badge/external%20connections-0-0f766e)

A local, key-holding ChromaDB vault for [Yankee AI](https://github.com/isods/yankeeai), and a measured answer to one question:

> If a retrieval-augmented assistant has to keep sensitive documents on the user's own machine, what does privacy actually cost, and what does it actually buy?

Entry for the **6th World Championship in Data Science & AI (ISODS, 2026/27)** — *Privacy-First Agentic AI with Yankee AI and Chroma DB*. Track: **Healthcare & Life Sciences**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/pipeline.png">
  <img alt="VaultRAG pipeline: fetch, chunk, embed, protect, serve to Yankee AI, all on one machine" src="figures/pipeline.png">
</picture>

## What this shows

- **Privacy here is a cost curve, not a yes/no.** Vector rotation keeps retrieval identical (0.775 vs 0.773 Recall@10) and cuts the text an attacker recovers by 82% (token F1 0.266 to 0.049). It is obfuscation with a measured breaking point, not encryption.
- **The breaking point is 250 aligned pairs.** Give an attacker matched (plaintext, stored-vector) pairs and a linear map recovers 0.25 of the text at 250 pairs, with cosine 0.96 to 0.99 to the true vector. The protection removes the *free* attack, not the information.
- **The finding holds across all three embedders Yankee AI ships** (BGE Small, BGE Base, multilingual MiniLM): plain 0.28 recovered, rotated 0.04 to 0.08, worst-case variant 0.09.
- **Nothing leaves the machine.** An audit hook records 0 external connections during a full ingest-and-query cycle, and 3 on a positive control, so a clean run means something.

## What it does

1. Ingests a medical corpus into **ChromaDB** (cosine HNSW, local, no server).
2. Embeds with **BGE Small**, one of the three embedding models Yankee AI ships, so an exported collection is directly queryable inside the app.
3. Optionally **protects the stored vectors** (per-vault rotation, optional noise and quantization) so the database file on its own does not hand back the text.
4. Serves retrieval to Yankee AI two ways: a **`POST /search` Knowledge Library service** that holds the key, or a **raw Chroma archive** the app imports with no glue code.
5. **Measures everything**: retrieval quality, the text an inversion attack recovers, query latency, index size, and whether a single byte left the machine.

## The case study page

A full write-up of the work as a page, with the figures and the video embedded: **https://ahmedali3ff.github.io/vaultrag/**

The screenshots below are of that page, captured from the built page rather than drawn.

| | |
|---|---|
| ![case study hero](figures/case-study/hero.png) | ![case study cost](figures/case-study/cost.png) |
| The claim, stated as a number: 26.6% of a document's text recovered before protection, 4.9% after. | What the vault costs to run: 0.786 Recall@10, 0.976 MRR@10, 0.66 ms per query, 59.5 MB, no GPU. |
| ![case study attack](figures/case-study/attack.png) | ![case study breaking point](figures/case-study/breaking.png) |
| The attack and the 82% it takes back, with the held-out slice it is measured on. | The honest part: direction recovered and text recovered as an attacker buys aligned pairs. |

## Results (measured, not estimated)

Corpus: 4,534 documents (3,348 PubMedQA gold paragraphs + 1,186 PubMed abstracts as distractors), 12,753 chunks, 384-dim, CPU only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/corpus.png">
  <img alt="Corpus build: 1,000 PubMedQA questions to 4,534 documents to 12,753 chunks into ChromaDB" src="figures/corpus.png">
</picture>

*What the vault was built from and what came out of it, read from `data/corpus/recursive/stats.json` at figure build time. 4,422 of the 4,534 documents produce at least one chunk; the rest are too short to clear the 8-word minimum, which is the floor behind the Recall numbers below.*

Baseline on all 1,000 questions: **Recall@10 0.786, MRR@10 0.976, NDCG@10 0.812, 0.66 ms per query, 59.5 MB on disk.** One floor to keep in mind when comparing: 86 of the 1,000 questions have a gold paragraph that produced no chunk (it falls under the 8-word minimum), so Recall@K for those is capped below 1.0 by construction. See the [dataset card](docs/DATASET_CARD.md). The frontier below uses a 200-question slice for speed, which is why its absolute numbers are a point lower.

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

### Does the result depend on the embedding model?

Yankee AI ships three embedders. The same corpus, chunking and attack were run against each (300 questions, 600 distractor abstracts, 6,568 chunks; `results/cross_model_summary.json`):

| embedder | dim | Recall@10 | MRR@10 | NDCG@10 | plain vectors | rotation protected | worst rotated variant |
|---|---|---|---|---|---|---|---|
| **BGE Base** | 768 | **0.853** | **0.983** | **0.870** | 0.291 | 0.042 | 0.061 |
| BGE Small | 384 | 0.796 | 0.968 | 0.822 | 0.279 | 0.037 | 0.047 |
| Multilingual MiniLM | 384 | 0.686 | 0.933 | 0.714 | 0.277 | 0.078 | 0.089 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/cross_model.png">
  <img alt="Recall@10 and inversion token F1 for BGE Small, BGE Base and multilingual MiniLM" src="figures/cross_model.png">
</picture>

*Left: what each embedder buys on retrieval. Right: what rotation costs an attacker, same attack on each. BGE Base is the best retriever and the multilingual model the weakest on English text, but the privacy result barely moves: every embedder leaks about 0.28 of the text plain and under 0.09 protected.*

The multilingual model is the weakest case for the protection (0.078 residual, 3.6x drop rather than 6.9x), and it is reported that way rather than dropped from the table.

### Chunking

Measured on a 120-question subset with the same embedder:

| strategy | chunks | words/chunk | Recall@10 |
|---|---|---|---|
| fixed 60 words | 1,357 | 45.9 | 0.889 |
| **recursive 60 words** | **1,082** | 50.0 | **0.897** |
| sentence per chunk | 1,636 | 22.5 | 0.799 |

Sentence-level chunking costs nine points of Recall@10 and produces 51% more vectors. Recursive packing is the default.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/chunking.png">
  <img alt="Recall@10 and vector count for fixed, recursive and sentence chunking" src="figures/chunking.png">
</picture>

*Left: what each chunker retrieves on the same 120 questions. Right: what it costs in vectors and how many words each one carries. Sentence chunking is the worst on both axes, which is why it is not the default.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/frontier.png">
  <img alt="Privacy against retrieval: each configuration plotted by Recall@10 and text recovered by inversion" src="figures/frontier.png">
</picture>

*The trade-off in one picture: rightward is better retrieval, upward is more text leaked. The rotated points sit almost directly above the plain ones, which is the whole result: protection moved the vertical axis and left the horizontal one alone. The noise configurations are the ones that drift left, paying recall for no measurable privacy.*

**The rotation is free.** It preserves every dot product, so retrieval is unchanged (0.775 vs 0.773) while the text an attacker recovers drops by 82% (0.266 → 0.049).

**Noise is not.** At every σ that stays inside the noise floor of retrieval it adds no measurable protection, and by σ=0.05 it has cost 15 points of Recall@10. Reported as a negative result rather than tuned away.

**Quantization buys size, not privacy.** int8 alone leaves leakage unchanged.

**And here is where the rotation breaks.** An attacker who obtains aligned (plaintext, stored-vector) pairs can fit the linear map and undo it:

| aligned pairs | 0 | 5 | 10 | 25 | 50 | 100 | 250 | plain |
|---|---|---|---|---|---|---|---|---|
| tokens recovered (F1) | 0.049 | 0.067 | 0.082 | 0.121 | 0.166 | 0.203 | 0.249 | 0.266 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/alignment.png">
  <img alt="Token F1 recovered as the number of aligned pairs grows from 0 to 250" src="figures/alignment.png">
</picture>

So the claim this project makes is deliberately narrow: **rotation raises the cost of inversion from "anyone with the public embedding model" to "someone holding a few hundred aligned pairs", and it does not survive an attacker who has them.** It is obfuscation with a measured breaking point, not cryptography, and the writeup says so in those words.

**Nothing leaves the machine.** An audit hook records every socket connect, DNS lookup and URL open during a full ingest-and-query cycle: **0 external connections**. The same hook catches 3 events on a positive control, so a clean run means something.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/audit.png">
  <img alt="Audit hook: 3 external connections on the positive control, 0 during the full ingest and query cycle" src="figures/audit.png">
</picture>

*The control is the point. The same instrument that records 0 for the vault records 3 for one real HTTPS request (URL open, DNS lookup, TCP connect), so the clean row is a measurement rather than an absence of instrumentation. Data: `results/egress_audit.json`.*

## Quickstart

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/cli.png">
  <img alt="A real CLI session: vaultrag --help, the measured baseline read from results, and the claims check passing" src="figures/cli.png">
</picture>

*Not a mock-up: `scripts/make_cli_shot.py` runs these commands and draws the image from their output, so the screenshot cannot drift from the tool. It deliberately shows no latency, because a timing captured on a busy machine would contradict the measured table above.*

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # 110 packages, every one pinned: the environment the numbers came from
make data      # PubMedQA + 2,500 PubMed abstracts (cached to data/raw)
make corpus    # chunk + golden set
make index     # embed + build ChromaDB  (the only slow step)
make all       # baseline, attacks, HNSW sweep, export, egress audit
```

Everything above is one CLI, so an experiment can be re-run exactly as it was recorded:

```bash
vaultrag --model bge_base --strategy recursive frontier
vaultrag --model multilingual attacks --pool 900 --targets 250
vaultrag reproduce            # re-derives every number in the writeup from results/
```

One wrinkle worth stating for anyone rebuilding the corpus: document and chunk ids are a ten-hex prefix of the text hash. The published `v1.0.0` archive was built before that hash changed from sha1 to sha256, so a fresh build produces different ids for identical content, with identical chunk boundaries and identical metrics. The results table is unaffected, but a rebuild invalidates the cached vectors that carry the old ids: run `vaultrag vectors` (which re-embeds) after `vaultrag corpus`, and evaluation reproduces the same numbers. Mixing a fresh corpus with old cached vectors scores zero, which is the one way to get this wrong.

Serve it to Yankee AI:

```bash
vaultrag serve --db data/db/bge_small_recursive --port 8765
# Yankee AI -> Bookshelf icon -> Add Library
#   Name:     VaultRAG
#   Endpoint: http://127.0.0.1:8765/search
```

The endpoint contract is not guessed. It is taken from Yankee AI's own demo server: `POST /search` with `{"query": ..., "top_k": ...}` returns a JSON array of `{"text": ..., "score": ...}`.

## Layout

```
vaultrag/
  corpus.py        PubMedQA + PubMed -> documents, chunks, golden set
  embed.py         FastEmbed ONNX wrapper, pinned to Yankee AI's three models
  index.py         ChromaDB build/query, HNSW parameters
  privacy.py       rotation, noise, int8/binary quantization
  attacks.py       dictionary, linear-inversion, alignment and black-box greedy attacks
  experiments.py   every experiment as a function the CLI calls
  cli.py           vaultrag fetch|corpus|index|eval|frontier|attacks|sweep|audit|serve|mcp
  server.py        POST /search service for Yankee AI Knowledge Libraries
  audit.py         network egress audit with a positive control
  claims.py        checks every number in the writeup against results/
tests/             58 fast tests + one slow end-to-end test with the real model
results/           every number in the writeup, as JSON
figures/           generated by scripts/make_figures.py (light and dark)
writeup/           the research report
```

## Honest limitations

- The corpus is public so judges can reproduce it. The privacy measurements are properties of the **storage and retrieval path**, not of the corpus: they are made on a held-out slice the attacker's model never saw.
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/hnsw.png">
  <img alt="Recall@10 against brute force as ef_search grows, for three HNSW M values" src="figures/hnsw.png">
</picture>

*Where the graph stops being approximate: from M=16 upward recall against brute force is 1.000 across every ef_search, which is why this is reported as a scale finding rather than an HNSW contribution.*

- 12,753 vectors is a small vault. At this size HNSW is exact at M=16 and above (see `results/hnsw_sweep.json`), so the index tuning here is about latency and memory, not accuracy.
- The inversion attack is a trained linear probe, a nearest-neighbour dictionary baseline, and a black-box greedy word-substitution attack, not an iterative LLM-guided inversion. The greedy family reaches only 0.02 to 0.07 F1 on plain vectors and cannot run at all against rotated ones (it must score candidates in the same space), so it is reported as a negative result rather than as evidence the protection holds. Stronger attacks exist and would likely recover more from the plain vault; that makes the *plain* number conservative, not the protected one optimistic.
- No claim is made that rotation is cryptographic. The alignment curve exists to show exactly how much it is worth.

## License

MIT.
