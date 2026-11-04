# --- Variables ---
USER = $(shell whoami)
DOC_SRC = docs/src/
DOC_OUT = /home/$(USER)/docs_output
SRC_DIR = src/

# User-agnostic cache directory (internal to the container to avoid bind-mount issues)
# Using /tmp ensures write access regardless of who owns the project folder.
PYTEST_CACHE = /tmp/pytest_$(USER)
DOCTREE_CACHE = /tmp/sphinx_cache

# Fast runs (test-fast / cov-fast): skip the slow Terzaghi consolidation integration tests
SLOW_TESTS = --ignore=tests/integration/analytical_consolidation_1D

# make demos-asimov: smoke run of every demo in the fenicsoft image (override on the command line)
DEMOS_IMAGE ?= fenicsoft:latest
DEMOS_NP ?= 16
DEMOS_MEM ?= 128g

# make ci-image: CI image ("env" stage of the fenicsoft Dockerfile) pushed to the project's Artifactory Docker
# repository, where the GitLab CI jobs pull it (see .gitlab-ci.yml). ARTIFACTORY_USER is <project name>-<project id>.
ARTIFACTORY_USER ?=
CI_IMAGE ?= bin.koda.cnrs.fr/$(ARTIFACTORY_USER)-local-docker/fenicsoft-ci
CI_IMAGE_TAG ?= latest

.PHONY: install test test-fast cov cov-fast clean docs help linter format demos demos-all demos-asimov ci-image

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install   Install dependencies and configure the environment"
	@echo "  linter     Execute ruff check"
	@echo "  format     Execute ruff format"
	@echo "  test      Run tests using pytest"
	@echo "  test-fast Run tests without tests/integration/analytical_consolidation_1D (slow)"
	@echo "  cov       Run tests and generate coverage reports (terminal + HTML)"
	@echo "  cov-fast  Same as cov without analytical_consolidation_1D (no coverage threshold)"
	@echo "  docs      Build documentation using Sphinx"
	@echo "  demos     Smoke run of the demos, one increment per step (DEMOS_ARGS=\"--only REGEX --np N\")"
	@echo "  demos-all Same, heavy applications included"
	@echo "  demos-asimov  demos-all in the $(DEMOS_IMAGE) image, $(DEMOS_NP) ranks, $(DEMOS_MEM) (run on asimov)"
	@echo "  ci-image  Build the CI image and push it to Artifactory (ARTIFACTORY_USER=<project name>-<project id>)"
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

test-fast:
	pytest -v --tb=short $(SLOW_TESTS) -o "cache_dir=$(PYTEST_CACHE)"

cov:
	pytest -v --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html --cov-branch --cov-fail-under=90 -o "cache_dir=$(PYTEST_CACHE)"

cov-fast:
	pytest -v $(SLOW_TESTS) --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html --cov-branch -o "cache_dir=$(PYTEST_CACHE)"

docs:
	@mkdir -p $(DOC_OUT)
	@mkdir -p $(DOCTREE_CACHE)
	export PATH="/home/$(USER)/.local/bin:$(PATH)" && \
	sphinx-build -W -v -P -E -a -d $(DOCTREE_CACHE) -b html $(DOC_SRC) $(DOC_OUT)

demos:
	bash demos/run_demos.sh $(DEMOS_ARGS)

demos-all:
	bash demos/run_demos.sh --all $(DEMOS_ARGS)

# The clone is mounted on /app, its sources first on PYTHONPATH (no image rebuild), git trusts /app, JIT cache kept.
demos-asimov:
	@docker image inspect $(DEMOS_IMAGE) > /dev/null 2>&1 || { echo "Image $(DEMOS_IMAGE) missing: build docker/fenicsoft/Dockerfile."; exit 1; }
	docker run --rm $$([ -t 1 ] && echo -t) -u $$(id -u):$$(id -g) \
		--cpus=$(DEMOS_NP) --memory=$(DEMOS_MEM) --shm-size=32g \
		--mount type=bind,src=$(CURDIR),dst=/app \
		--mount type=volume,src=fenicsoft-dijitso-cache-$(USER),dst=/home/fenicsoft_user/.cache/dolfin \
		-e PYTHONPATH=/app/src -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/app \
		-w /app $(DEMOS_IMAGE) bash demos/run_demos.sh --all --np $(DEMOS_NP) $(DEMOS_ARGS)

# Needs internet access (ghcr.io, Ubuntu mirrors, PyPI, GitHub) and `docker login bin.koda.cnrs.fr` first.
ci-image:
	@[ -n "$(ARTIFACTORY_USER)" ] || { echo "Set ARTIFACTORY_USER=<project name>-<project id>."; exit 1; }
	docker build --target env -t $(CI_IMAGE):$(CI_IMAGE_TAG) -f docker/fenicsoft/Dockerfile .
	docker push $(CI_IMAGE):$(CI_IMAGE_TAG)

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