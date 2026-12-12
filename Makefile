PYTHON ?= python

.PHONY: chunks inspect test lint check-sources

chunks:  ## PDFs in data/raw -> data/processed/chunks.jsonl
	$(PYTHON) -m studybot.ingest --config configs/ingest.yaml --out data/processed/chunks.jsonl

inspect:  ## stats, warnings and 10 random chunks to read by eye
	$(PYTHON) -m studybot.inspect_chunks --chunks data/processed/chunks.jsonl -n 10

test:
	$(PYTHON) -m pytest -q

check-sources:  ## download the PDFs and run the weekly check locally
	$(PYTHON) -m studybot.check_sources --download --full

lint:
	$(PYTHON) -m ruff check src tests

evalset:
	python -m studybot.evalset --review data/eval/review.md
