.PHONY: install test lint figures bench

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests examples benchmarks

figures:
	python examples/make_figures.py

bench:
	python benchmarks/benchmark.py
