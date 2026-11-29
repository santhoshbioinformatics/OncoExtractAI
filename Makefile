PYTHON_BOOTSTRAP ?= python3.13
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
PATH := $(abspath $(VENV))/bin:$(PATH)
export PATH

.PHONY: setup lock lint type-check test coverage run-app run-pipeline

setup:
	@test -x "$(PYTHON)" || "$(PYTHON_BOOTSTRAP)" -m venv "$(VENV)"
	"$(PYTHON)" -m pip install -r requirements-dev.txt
	"$(PYTHON)" -m pip install --no-deps -e .

lock:
	CUSTOM_COMPILE_COMMAND="make lock" "$(PYTHON)" -m piptools compile --allow-unsafe --strip-extras -c requirements-platform.txt -o requirements.txt pyproject.toml
	CUSTOM_COMPILE_COMMAND="make lock" "$(PYTHON)" -m piptools compile --allow-unsafe --strip-extras --extra dev -c requirements-platform.txt -c requirements.txt -o requirements-dev.txt pyproject.toml
	printf '\n-r requirements-platform.txt\n' >> requirements.txt
	printf '\n-r requirements-platform.txt\n' >> requirements-dev.txt

lint:
	"$(PYTHON)" -m ruff check .
	"$(PYTHON)" -m ruff format --check app.py review_dataset.py apps src scripts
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

run-pipeline:
	"$(PYTHON)" -m oncoextract draft
