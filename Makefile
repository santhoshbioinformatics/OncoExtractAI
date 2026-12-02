PYTHON_BOOTSTRAP ?= python3.13
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PATH := $(abspath $(VENV))/bin:$(PATH)
export PATH

.PHONY: setup lock reviewer-lock lint type-check test coverage run-app run-product run-webhooks run-pipeline

setup:
	@test -x "$(PYTHON)" || "$(PYTHON_BOOTSTRAP)" -m venv "$(VENV)"
	"$(PYTHON)" -m pip install -r requirements-dev.txt
	"$(PYTHON)" -m pip install --no-deps -e .

lock:
	CUSTOM_COMPILE_COMMAND="make lock" "$(PYTHON)" -m piptools compile --allow-unsafe --strip-extras -c requirements-platform.txt -o requirements.txt pyproject.toml
	CUSTOM_COMPILE_COMMAND="make lock" "$(PYTHON)" -m piptools compile --allow-unsafe --strip-extras --extra dev -c requirements-platform.txt -c requirements.txt -o requirements-dev.txt pyproject.toml
	printf '\n-r requirements-platform.txt\n' >> requirements.txt
	printf '\n-r requirements-platform.txt\n' >> requirements-dev.txt
	$(MAKE) reviewer-lock

reviewer-lock:
	CUSTOM_COMPILE_COMMAND="make reviewer-lock" "$(PYTHON)" -m piptools compile --strip-extras -c requirements.txt -o requirements-reviewer.txt requirements-reviewer.in
	@if ! grep -q '^watchdog==' requirements-reviewer.txt; then \
		awk '/^watchdog==/ {print "\n" $$0}' requirements-platform.txt >> requirements-reviewer.txt; \
	fi

lint:
	"$(PYTHON)" -m ruff check .
	"$(PYTHON)" -m ruff format --check app.py product_app.py review_dataset.py apps src scripts
	$(MAKE) type-check

type-check:
	"$(PYTHON)" -m mypy

test:
	"$(PYTHON)" -m pytest

coverage:
	"$(PYTHON)" -m coverage run -m pytest
	"$(PYTHON)" -m coverage report

run-app:
	"$(PYTHON)" -m streamlit run review_dataset.py --server.address=127.0.0.1

run-product:
	"$(PYTHON)" -m streamlit run product_app.py --server.address=127.0.0.1 --server.port=8500 --client.showErrorDetails=none

run-webhooks:
	"$(PYTHON)" -m oncoextract.product.webhooks

run-pipeline:
	"$(PYTHON)" -m oncoextract draft
