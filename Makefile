# Prefer the project virtualenv, then python3, then python (no activation needed).
PYTHON ?= $(firstword $(wildcard .venv/bin/python .venv/Scripts/python.exe) $(shell command -v python3 2>/dev/null) $(shell command -v python 2>/dev/null))

.PHONY: help install test train analyze figures notebooks report web export all clean

help:  ## List targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-10s %s\n", $$1, $$2}'

install:  ## Install Python dependencies and the linreg package
	$(PYTHON) -m pip install -r requirements.txt

test:  ## Run the test suite (locks the reference results)
	$(PYTHON) -m pytest -q

train:  ## Train the 9 models, write models/ (not committed)
	$(PYTHON) -m linreg.train

analyze:  ## Re-run all tests of the report, write report/tables/*.tex
	$(PYTHON) scripts/analyze.py

figures:  ## Write pgfplots data to report/figures/data/
	$(PYTHON) scripts/plot_data.py

notebooks:  ## Execute both notebooks in place (about 10 minutes)
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_models.ipynb

report:  ## Build report/main.pdf with pdfLaTeX
	cd report && latexmk main.tex

export:  ## Export M3h and M8b to web/public/model.json
	$(PYTHON) -m linreg.export_web

web: export  ## Build the CO2 Studio web app into web/dist
	cd web && npm ci && npm run build

all: test analyze figures report  ## Reproduce every number, table and figure, then the PDF

clean:  ## Remove build outputs
	cd report && latexmk -C
	rm -rf models scripts/out web/dist
