# VaultRAG. `make all` reproduces every number in the writeup.
# The pipeline lives in the `vaultrag` package; this file only orders the stages.
PY ?= python3
MODEL ?= bge_small
STRATEGY ?= recursive
V ?= $(PY) -m vaultrag.cli --model $(MODEL) --strategy $(STRATEGY)

.PHONY: install data corpus index vectors baseline frontier attacks sweep chunking export audit check figures all clean

install:
	$(PY) -m pip install -e ".[dev]"

data:
	$(V) fetch

corpus: data
	$(V) corpus

index: corpus
	$(V) index

vectors: index
	$(V) vectors

baseline: index
	$(V) eval

frontier: vectors
	$(V) frontier

attacks: vectors
	$(V) attacks

sweep: vectors
	$(V) sweep

chunking: data
	$(V) chunking

export: index
	$(V) export

audit:
	$(V) audit

check:
	$(PY) -m pytest -q
	$(PY) scripts/check_slides.py
	$(PY) scripts/check_claims.py

figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_banner.py
	$(PY) scripts/make_cli_shot.py
	$(PY) scripts/make_cover.py
	VAULTRAG_DARK=1 $(PY) scripts/make_figures.py
	VAULTRAG_DARK=1 $(PY) scripts/make_banner.py
	VAULTRAG_DARK=1 $(PY) scripts/make_cli_shot.py

all: baseline frontier attacks sweep chunking export audit check

clean:
	rm -rf data/corpus data/db data/vectors
