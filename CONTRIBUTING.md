# Contributing to OncoExtractAI-QA

## Set up the project

Install Python 3.13, Git, Make, and Tesseract with English language data. From the checkout root, install the locked development environment and enable Git hooks.

```sh
make setup
source .venv/bin/activate
pre-commit install
```

Commit from the activated environment so the hooks can find Ruff, mypy, and the secret scanner. For external data paths or container setup, see the [configuration guide](configs/README.md) and [quality and container guide](docs/QUALITY.md).

## Protect source data and reviews

- Treat all report text and evidence as sensitive. Keep real report PDFs, OCR text, screenshots, drafts, review JSON, datasets, evaluation exports, model weights, and secrets out of Git, issues, and pull requests.
- Keep original inputs and saved legacy reviews read-only. Use configured external paths for private inputs and separate working paths for new outputs. Test against synthetic fixtures or disposable copies. Use `tmp_path` for test files and write destinations.
- Preserve the four field definitions, status meanings, completion rules, and backward compatibility with existing review JSON. Describe any proposed changes to those rules explicitly in the pull request. Keep review reads and writes behind `ReviewService` so the UI retains validation and revision checks.
- Keep AI-assisted reviews out of human ground truth. For a model study, follow the [pipeline guide](docs/PIPELINE.md) for the exact approval and evaluation inputs.

## Verify your changes

```sh
make lint
make coverage
```

`make lint` runs Ruff, the format check, and mypy. `make coverage` runs pytest and applies the 80% package coverage gate with branch measurement enabled. The suite skips the legacy-schema check when the private corpus is absent. For an authorized compatibility check, point `ONCOEXTRACT_SCHEMA_REVIEW_DIR` at a disposable copy outside the checkout.

Use pytest for pipeline and service behavior and Streamlit `AppTest` for reviewer interactions. For UI changes, also run `make run-app` with synthetic inputs and a disposable working directory. Exercise the affected controls through the normal review flow, including saving and reopening when the change touches persistence.

When dependencies change, run `make lock` to regenerate the runtime, development, and reviewer locks. Include the resulting lock changes in the same pull request.

## Submit a change

1. Work on a branch and make small, descriptive commits. Review `git diff --cached --name-only` before committing and inspect the staged diff for sensitive material or unrelated files.
2. Record user-visible changes in [CHANGELOG.md](CHANGELOG.md) and explain significant design or compatibility decisions in [docs/DECISIONS.md](docs/DECISIONS.md).
3. Open a pull request with the change, a reproducible synthetic example where relevant, and the checks you ran. For a bug report, include the app entry point, Python and Streamlit versions, and a sanitized traceback when available.
4. Check the GitHub Actions workflow on the pull request. It runs lint, type checking, and the coverage-gated test suite on pushes and pull requests.

## License

Project code is available under the [MIT License](LICENSE.md).
