# --- Variables ---
USER = $(shell whoami)
DOC_SRC = docs/src/
DOC_OUT = /home/$(USER)/docs_output
SRC_DIR = src/

# User-agnostic cache directory (internal to the container to avoid bind-mount issues)
# Using /tmp ensures write access regardless of who owns the project folder.
PYTEST_CACHE = /tmp/pytest_$(USER)
DOCTREE_CACHE = /tmp/sphinx_cache

# Fast runs (test-fast / cov-fast): skip the slow Terzaghi consolidation and demo identification integration tests
# CI runs (cov-ci): also skip the tests launching mpirun on several ranks (marker mpi, see tests/conftest.py)
SLOW_TESTS = --ignore=tests/integration/analytical_consolidation_1D \
	--ignore=tests/integration/optimisation/test_demo_identifications.py

# dolfin_mech (restructured): release of https://github.com/SoftTissueMechaniX/dolfin_mech installed by make install
# and by make ci-image (same default as ARG DOLFIN_MECH_REF of the Dockerfiles)
DOLFIN_MECH_REF ?= v2026.12.1
DOLFIN_MECH_URL = git+https://github.com/SoftTissueMechaniX/dolfin_mech.git@$(DOLFIN_MECH_REF)

# make demos-asimov: smoke run of every demo in the fenicsoft image (override on the command line)
DEMOS_IMAGE ?= fenicsoft:latest
DEMOS_NP ?= 16
DEMOS_MEM ?= 128g

# make ci-image: CI image ("env" stage of the fenicsoft Dockerfile), exported as a file system archive and uploaded
# to the project's Artifactory generic repository, where the GitLab CI test jobs download it (see .gitlab-ci.yml).
# ARTIFACTORY_USER is <project name>-<project id>.
ARTIFACTORY_USER ?= fenicsoft-4568
CI_IMAGE_URL ?= https://bin.koda.cnrs.fr/artifactory/$(ARTIFACTORY_USER)-local-generic/fenicsoft-ci
CI_IMAGE_TAG ?= latest

.PHONY: install test test-fast cov cov-fast cov-ci clean docs help linter format demos demos-all demos-asimov ci-image

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install   Install dolfin_mech $(DOLFIN_MECH_REF), the package [dev,docs] and the pre-commit hooks"
	@echo "  linter     Execute ruff check"
	@echo "  format     Execute ruff format"
	@echo "  test      Run tests using pytest"
	@echo "  test-fast Run tests without the slow ones (analytical_consolidation_1D, demo identifications)"
	@echo "  cov       Run tests and generate coverage reports (terminal + HTML)"
	@echo "  cov-fast  Same as cov without the slow tests (no coverage threshold)"
	@echo "  cov-ci    Same as cov-fast without the mpirun tests (marker mpi): GitHub Actions"
	@echo "  docs      Build documentation using Sphinx"
	@echo "  demos     Smoke run of the demos, one increment per step (DEMOS_ARGS=\"--only REGEX --np N\")"
	@echo "  demos-all Same, heavy applications included"
	@echo "  demos-asimov  demos-all in the $(DEMOS_IMAGE) image, $(DEMOS_NP) ranks, $(DEMOS_MEM) (run on asimov)"
	@echo "  ci-image  Build the CI image and upload its file system to Artifactory (ARTIFACTORY_TOKEN=<token>)"
	@echo "  clean     Remove temporary files and build artifacts and all outputs."
install:
	# dolfin_mech first: its release is not on PyPI, pip would not find the version required by pyproject.toml
	pip install "$(DOLFIN_MECH_URL)"
	pip install -e '.[dev,docs]'
	pre-commit install
	git config core.editor "nano"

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

cov-ci:
	pytest -v $(SLOW_TESTS) -m "not mpi" --cov=$(SRC_DIR) --cov-report=term-missing --cov-report=html --cov-branch -o "cache_dir=$(PYTEST_CACHE)"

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

# Needs internet access (ghcr.io, Ubuntu mirrors, PyPI, GitHub) and an Artifactory token (identity token generated in
# the bin.koda.cnrs.fr web interface) in ARTIFACTORY_TOKEN. The runners cannot start the image: the CI unpacks its
# file system and runs the tests in a chroot. The ENV of the image is lost by the export: it goes to /etc/ci-image.env.
# Set CI_IMAGE_UPLOAD=0 to only build build/fenicsoft-ci.tar.gz.
CI_IMAGE_UPLOAD ?= 1
ci-image:
	@[ "$(CI_IMAGE_UPLOAD)" = 0 ] || [ -n "$$ARTIFACTORY_TOKEN" ] || { echo "Set ARTIFACTORY_TOKEN=<token>."; exit 1; }
	docker build --target env --build-arg DOLFIN_MECH_REF=$(DOLFIN_MECH_REF) -t fenicsoft-ci:$(CI_IMAGE_TAG) \
		-f docker/fenicsoft/Dockerfile .
	docker rm -f fenicsoft-ci-export > /dev/null 2>&1 || true
	docker create --name fenicsoft-ci-export fenicsoft-ci:$(CI_IMAGE_TAG)
	mkdir -p build
	docker inspect --format '{{range .Config.Env}}export {{printf "%q" .}}{{"\n"}}{{end}}' \
		fenicsoft-ci:$(CI_IMAGE_TAG) > build/ci-image.env
	docker cp build/ci-image.env fenicsoft-ci-export:/etc/ci-image.env
	docker export fenicsoft-ci-export | gzip > build/fenicsoft-ci.tar.gz
	docker rm fenicsoft-ci-export
	[ "$(CI_IMAGE_UPLOAD)" = 0 ] || curl -fS --progress-bar -H "Authorization: Bearer $$ARTIFACTORY_TOKEN" \
		-T build/fenicsoft-ci.tar.gz "$(CI_IMAGE_URL)/$(CI_IMAGE_TAG).tar.gz"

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