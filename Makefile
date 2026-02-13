# --- Variables ---
DOC_SRC = docs/src/
DOC_OUT = docs/build_docs/
SRC_DIR = src/

.PHONY: install test cov clean docs help linter

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install   Install dependencies and configure the environment"
	@echo "  linter     Execute ruff check"
	@echo "  test      Run tests using pytest"
	@echo "  cov       Run tests and generate coverage reports (terminal + HTML)"
	@echo "  docs      Build documentation using Sphinx"
	@echo "  clean     Remove temporary files and build artifacts"
install:
	# pip install dolfin_mech
	pip install "git+https://github.com/mgenet/dolfin_mech.git@devel"
	pip install -e '.[dev,docs]'
	pre-commit install
	git config core.editor "nano"


linter:
	ruff check

test:
	pytest -v --tb=short

cov:
	pytest -v --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html

docs:
	rm -rf docs/src/api/ docs/src/api_toc.md docs/build_docs/
	mkdir -p $(DOC_OUT)
	sphinx-build -b html $(DOC_SRC) $(DOC_OUT)

clean:
	rm -rf .pytest_cache .ruff_cache .venv build/ dist/ htmlcov/ 
	rm -rf $(DOC_OUT) $(DOC_SRC)/api/ 
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "outputs" -exec rm -rf {} +