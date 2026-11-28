# Convenience targets. Run `make help` for the list.
PY ?= python

.PHONY: help install test arxiv products analyze clean

help:
	@echo "make install   install dependencies (CPU PyTorch)"
	@echo "make test      run the 144 automated tests"
	@echo "make arxiv     run the main ogbn-arxiv grid (6 seeds, about 2.5 h on a laptop CPU)"
	@echo "make products  run the small ogbn-products study (GPU or 10 GB free RAM)"
	@echo "make analyze   recompute statistics and figures from results/*/results.csv"

install:
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest tests

arxiv:
	$(PY) -m src.run --dataset ogbn-arxiv --budgets p0.005,p0.01,p0.02,p0.05,p0.1 \
	  --strategies random,entropy,margin,coreset,degree,shift_margin --ssl none,pseudo \
	  --seeds 0,1,2,3,4,5 --max_batch 2000 --out results/ogbn-arxiv/results.csv

products:
	$(PY) -m src.run --dataset ogbn-products --budgets 500,2000,5000,20000 \
	  --strategies random,margin,shift_margin --ssl none,pseudo \
	  --seeds 0,1,2 --max_batch 5000 --out results/ogbn-products/results.csv

analyze:
	$(PY) -m src.analyze results/ogbn-arxiv/results.csv --outdir results/ogbn-arxiv/figures
	$(PY) -m src.analyze results/ogbn-products/results.csv --outdir results/ogbn-products/figures

clean:
	find . -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .hypothesis
