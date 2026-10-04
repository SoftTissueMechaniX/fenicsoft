# --- Variables ---
USER = $(shell whoami)
DOC_SRC = docs/src/
DOC_OUT = /home/$(USER)/docs_output
SRC_DIR = src/

# User-agnostic cache directory (internal to the container to avoid bind-mount issues)
# Using /tmp ensures write access regardless of who owns the project folder.
PYTEST_CACHE = /tmp/pytest_$(USER)
DOCTREE_CACHE = /tmp/sphinx_cache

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
	pytest -v --tb=short -o "cache_dir=$(PYTEST_CACHE)"

cov:
	pytest -v --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html --cov-branch --cov-fail-under=90 -o "cache_dir=$(PYTEST_CACHE)"

docs:
	@mkdir -p $(DOC_OUT)
	@mkdir -p $(DOCTREE_CACHE)
	export PATH="/home/$(USER)/.local/bin:$(PATH)" && \
	sphinx-build -W -v -P -E -a -d $(DOCTREE_CACHE) -b html $(DOC_SRC) $(DOC_OUT)

clean:
	@echo "Cleaning up..."
	# Remove documentation build artifacts
	@if [ -d "$(DOC_OUT)" ]; then rm -rf $(DOC_OUT); fi
	@if [ -f "docs/src/api_toc.md" ]; then rm docs/src/api_toc.md; fi
	@if [ -d "$(DOC_SRC)/api/" ]; then rm -rf $(DOC_SRC)/api/; fi
	
	# Remove python/test/linter artifacts
	rm -rf .pytest_cache .ruff_cache .coverage .venv build/ dist/ htmlcov/ 
	
	# Remove internal container caches if they exist
	rm -rf $(PYTEST_CACHE)
	
	# Deep clean: remove __pycache__ and output folders
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "outputs" -exec rm -rf {} +
	@echo "Done."