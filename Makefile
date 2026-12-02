.PHONY: lint test reproduce bench all

lint:
	ruff check .

test:
	pytest -v

reproduce:
	python -m blockchain_aml.experiment --config configs/experiment.json --out results

bench:
	python bench/run_bench.py

all: test reproduce
