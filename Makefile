# --- Variables ---
DOC_SRC = docs/src/
DOC_OUT = ../docs/build_docs/
SRC_DIR = src/

.PHONY: install test cov clean docs help linter format

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install   Install dependencies and configure the environment"
	@echo "  linter     Execute ruff check"
	@echo "  format     Execute ruff format"
	@echo "  test      Run tests using pytest"
	@echo "  cov       Run tests and generate coverage reports (terminal + HTML)"
	@echo "  docs      Build documentation using Sphinx"
	@echo "  clean     Remove temporary files and build artifacts and all outputs."
install:
	pip install -e '.[dev,docs]'
	pre-commit install
	git config core.editor "nano"
	# reinstall dolfin_mech since not on pypi (dependency)
	pip install "git+https://github.com/th0maslavigne/dolfin_mech_devel_lavigne.git@master"

linter:
	ruff check

format:
	ruff format

test:
	pytest -v --tb=short

cov:
	pytest -v --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html

docs:
	mkdir -p $(DOC_OUT)
	sphinx-build -W -v -P -E -a -b html $(DOC_SRC) $(DOC_OUT)

clean:
	@if [ -d "$(DOC_OUT)" ]; then rm -rf $(DOC_OUT)*; fi # folder cannot be removed if bind
	@if [ -f "docs/src/api_toc.md" ]; then rm docs/src/api_toc.md; fi
	@if [ -d "$(DOC_SRC)/api/" ]; then rm -rf $(DOC_SRC)/api/; fi
	rm -rf .pytest_cache .ruff_cache .coverage .venv build/ dist/ htmlcov/ 
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "outputs" -exec rm -rf {} +