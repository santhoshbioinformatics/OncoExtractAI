# Tests and container setup

## Local checks

From the project root with Python 3.13 and Tesseract installed:

```sh
make setup
make lint
make coverage
```

`make lint` runs Ruff, the formatter check, and mypy. `make coverage` runs pytest and enforces at least 80% coverage across the `oncoextract` package, including branches in the coverage calculation. Use `make test` to run pytest without the coverage gate.

### Legacy review compatibility

The schema test uses the configured legacy review directory when it is available. It copies the JSON snapshots to temporary storage, loads each copy through the review service, and recomputes evidence for completed reviews. For a dedicated copy of the legacy corpus, run:

```sh
ONCOEXTRACT_SCHEMA_REVIEW_DIR=/private/path/to/copied-reviews make coverage
```

An explicitly configured corpus must exist and contain review JSONs. Clean checkouts skip this corpus check when the private source is absent. The ordinary suite uses synthetic fixtures and temporary working paths.

## GitHub Actions

The CI workflow runs on pushes and pull requests. It installs the locked dependencies and local Tesseract on Ubuntu, then runs the same lint, type, and coverage checks. CI uses the repository fixtures and the tests' disposable working directories.

## Run the reviewer in Docker

Install Docker Engine and the Compose plugin. The app uses the configured host paths for existing inputs:

| Compose variable | Host input |
| --- | --- |
| `ONCOEXTRACT_PDF_ROOT` | Primary source PDF directory |
| `ONCOEXTRACT_ALTERNATE_PDF_ROOT` | Alternate source PDF directory |
| `ONCOEXTRACT_DRAFT_DIR` | Existing machine drafts |
| `ONCOEXTRACT_LEGACY_REVIEW_DIR` | Existing review JSONs |
| `ONCOEXTRACT_MODEL_DIR` | Trusted model artifacts |

Set these values in the shell or in the local `.env` file. The Compose defaults point to the corresponding legacy checkout directories. Create each host directory before starting the service. An unused input can point to an empty directory. [Configuration guide](../configs/README.md)

```sh
docker compose config --quiet
docker compose up --build -d
```

Open http://127.0.0.1:8501. Set `ONCOEXTRACT_PORT` to use another host port. The image runs the app as a non-root user. If host input permissions require a particular Unix UID and GID, set `ONCOEXTRACT_UID` and `ONCOEXTRACT_GID` before building and initializing a new working volume.

The image uses the reviewer dependency lock. Run the extraction and model training pipeline with the standard Python environment. After changing dependencies, use `make lock` to refresh all locks.

For inputs readable only by your non-root Unix account, start the stack with that account's IDs:

```sh
ONCOEXTRACT_UID="$(id -u)" ONCOEXTRACT_GID="$(id -g)" docker compose up --build -d
```

The inputs are mounted read-only. The `review-work` volume stores working review overlays, final labels, and the attention cache. Use the same Compose project for subsequent launches to reopen its working volume. To index legacy attention flags from inside the running container:

```sh
docker compose exec reviewer python -m oncoextract index
```

Use `docker compose stop` when finished. The work volume persists across restarts. Treat the work volume and any downloaded exports as private.
