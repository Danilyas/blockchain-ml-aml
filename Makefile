.PHONY: lint test reproduce bench data real figures microbench all

lint:
	ruff check .

test:
	pytest -v

reproduce:
	python -m blockchain_aml.experiment --config configs/experiment.json --out results

bench:
	python bench/run_bench.py

data:
	python -m blockchain_aml.download --dataset all

real: data
	python -m blockchain_aml.real_experiment --config configs/real_experiment.json --out results/real

figures:
	python analysis/real_figures.py --real results/real --smoke results --out results/real/figures

microbench: data
	python bench/real_graph_microbench.py --out results/real/microbench.json

all: test reproduce figures
