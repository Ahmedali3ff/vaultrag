# VaultRAG - one command per stage. `make all` reproduces every number in the writeup.
PY ?= python3
CORPUS ?= data/corpus/recursive
DB ?= data/db/bge_small_recursive
VECTORS ?= data/vectors/bge_small_recursive.npz

.PHONY: setup data corpus index vectors baseline attacks sweep export audit check all

setup:
	$(PY) -m pip install -r requirements.txt

data:
	curl -sSL -o data/raw/ori_pqal.json https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json
	$(PY) scripts/fetch_pubmed_distractors.py --n 2500

corpus: data
	$(PY) scripts/prepare_corpus.py --strategy recursive --size 60 --distractors data/raw/pubmed_distractors.json

index: corpus
	$(PY) scripts/build_index.py

vectors: index
	$(PY) scripts/export_vectors.py

baseline: index
	$(PY) scripts/eval_retrieval.py --out results/baseline.json

attacks: vectors
	$(PY) scripts/run_attacks.py --out results/attacks.json

sweep: vectors
	$(PY) scripts/sweep_hnsw.py --out results/hnsw_sweep.json

export: index
	$(PY) scripts/export_chroma.py

audit:
	$(PY) scripts/run_audit.py --out results/egress_audit.json

check:
	$(PY) scripts/check_slides.py
	$(PY) scripts/check_claims.py

all: baseline attacks sweep export audit check
