# OncoExtractAI-QA

OncoExtractAI-QA is a browser workbench, research pipeline, and dataset reviewer for lung pathology reports. It extracts **histologic diagnosis, tumor size, pathological T category, and pathological N category**. Research teams can verify the source, resolve each field against its evidence, and export the reviewed answers. The dataset reviewer supports independent annotation and adjudication for TCGA lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC).

**Research use only.** The project has no clinical validation. It records pT and pN categories explicitly documented in the report and never derives them from tumor dimensions, node counts, or other findings.

## Quickstart

Use Python 3.13 and local Tesseract OCR with English language data. On macOS, run `brew install tesseract libomp` to install Tesseract and the XGBoost OpenMP runtime. On Ubuntu, run `sudo apt install tesseract-ocr tesseract-ocr-eng`.

```sh
make setup
```

For a cloud-synced checkout, `make setup VENV=/absolute/path/to/venv` keeps the environment on local disk. Pass the same `VENV` to later Make commands and use that environment's `bin/` in place of `.venv/bin/` below.

### Company extraction workspace

Use the workbench to verify a document, choose Logistic regression, Linear SVM, or XGBoost, and review the extracted fields with their source evidence. Configure the trusted model manifest, then run:

```sh
make run-product
```

Open `http://127.0.0.1:8500` and sign in or select **Create an account**. The workbench opens after authentication. Select **Load sample report** to try extraction with the included sample. The trial includes 10 extraction runs by default. [Product and Stripe setup](docs/PRODUCT.md)

The same app runs in Docker behind HTTPS. The hosting guide covers free hostnames, read-only model mounts, and a sample-only public demo. [Hosting guide](docs/HOSTING.md)

### Review prepared reports

Create a local `.env` if it is missing. This file is gitignored.

```sh
[ -e .env ] || cp .env.example .env
```

Set your approved source roots and private working directory in `.env`. The defaults discover compatible legacy inputs already present in the checkout. [Configuration guide](configs/README.md)

```sh
.venv/bin/oncoextract index
make run-app
```

Indexing is optional and lets the queue filter by draft attention flags. Open `http://127.0.0.1:8501`. The reviewer can open existing or newly prepared drafts. An empty queue prompts you to prepare drafts with the pipeline.

For a containerized reviewer, configure the five input mounts, then start the service. Existing inputs are mounted read-only and new review work lives in the named `review-work` volume. [Container guide](docs/QUALITY.md#run-the-reviewer-in-docker)

```sh
docker compose config --quiet
docker compose up --build -d
```

### Try the synthetic research demo

This separate entry point offers example reports, a three-model comparison, evidence validation, session-only review, and JSON/CSV export. Train fresh fixture weights in a temporary directory so the demo uses those weights for its evaluation.

```sh
(
  demo_root="$(mktemp -d)"
  export ONCOEXTRACT_WORK_ROOT="$demo_root/work"
  export ONCOEXTRACT_DEMO_DATA_DIR="$PWD/data"
  export ONCOEXTRACT_MODEL_DIR="$demo_root/model-input"
  export ONCOEXTRACT_MODEL_OUTPUT_DIR="$demo_root/models"
  export ONCOEXTRACT_SEED=13
  .venv/bin/python scripts/train_ml_model.py &&
    .venv/bin/python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8503
)
```

Open `http://127.0.0.1:8503`. Select a synthetic example to try extraction and review. To reproduce the results below, open **Research tools → Evaluation → Run synthetic evaluation**. The CSV download includes the raw counts and metric definitions.

## Architecture

```mermaid
flowchart TD
    accTitle: OncoExtractAI-QA architecture
    accDescr: PDF preparation feeds the reviewer. Approved human reviews feed a case-grouped model study. Synthetic fixtures feed the separate demo.
    pdfs["Source PDFs"] --> ocr["OCR + native text"]
    audit["Audit manifest"] --> ocr
    ocr --> extract["Evidence-checked extraction"]
    extract --> drafts["Machine drafts"]
    drafts --> reviewer["Streamlit reviewer"]
    pdfs --> reviewer
    legacy["Legacy reviews"] --> service["Review service"]
    reviewer <--> service
    service --> work["Revisioned working reviews"]
    work --> adjudicate["Adjudication + label export"]
    work --> approve["Operator-approved human snapshots"]
    adjudicate --> approve
    approve --> study["Case-grouped train + compare"]
    study --> results["Metrics + status confusion matrices"]
    fixtures["Bundled synthetic fixtures"] --> demo["Separate Streamlit research demo"]
    web["Company browser workbench"] <--> product["Company API · accounts, quotas, Stripe test billing"]
    product --> ocr
    product --> extract
```

`src/oncoextract/` contains configuration, input handling, OCR, extraction, models, evaluation, pipeline orchestration, and services. `apps/web_app/` contains the company API and website. `apps/review_app/` and `apps/demo_app/` are the research Streamlit interfaces. [Project and repository review](docs/PRODUCT_REVIEW.md)

## Pipeline

Configure the audit manifest, PDF roots, and a trusted logistic-regression model before preparing drafts. The Typer commands report batch progress and reuse cached results when their inputs match. Failed reports can be retried without regenerating successful work. [Pipeline guide](docs/PIPELINE.md)

| Command | Output |
| --- | --- |
| `.venv/bin/oncoextract ocr` | Native text and local OCR for flagged PDF pages, with page offsets |
| `.venv/bin/oncoextract extract` | Unverified model suggestions with evidence and QA metadata |
| `.venv/bin/oncoextract draft` | Review-compatible drafts in the working draft directory |
| `.venv/bin/oncoextract index` | Attention flags for the reviewer queue |
| `.venv/bin/oncoextract train --labels /private/path/approved-reviews.json` | Three supervised models trained on the same case split |
| `.venv/bin/oncoextract compare --labels /private/path/approved-reviews.json` | Held-out aggregates for the three models |
| `.venv/bin/oncoextract evaluate --labels /private/path/approved-reviews.json` | Per-field precision, recall, F1, documentation-status confusion matrices, and run provenance |
| `.venv/bin/oncoextract export --labels /private/path/approved-reviews.json` | An aggregate evaluation bundle |

`make run-pipeline` runs `draft` and computes prerequisites as needed. A model study requires completed, operator-approved human snapshots with matching digests. The CLI groups reports by case for the seeded holdout. It rejects AI-assisted or mixed-attribution labels, including `Sandy (AI-assisted)` in verification or revision history.

## Review workflow

1. Enter your reviewer name and choose the **Shared** lane for the common record or **Independent** for a separate review that can be adjudicated.
2. Filter the queue by cohort, status, or attention flag. Open a report, compare each PDF page with its transcription, and mark each page verified.
3. In **Annotate fields**, set each field's status and enter the value, evidence quote, and notes required by that status. Follow the inline guidance before marking the report complete. `pN0`, explicit `pNX`, and `not_documented` represent distinct states.
4. Check the saved revision after editing. If another session saved first, the reviewer warns about the stale revision and keeps pending edits on screen until you reload.
5. In **Adjudication**, compare two completed independent reviews, choose the authoritative transcription and field answers, then export the finalized human labels.

The reviewer opens a selected report on demand and writes working revisions atomically. Older review JSON remains readable. Exporting finalized labels does not grant study approval. [Reviewer guide](docs/REVIEWER_GUIDE.md)

## Results

**Illustrative synthetic results.** The three models were trained and scored on the same eight bundled fixture reports (32 annotated fields) with seed `13`. These scores describe only that in-sample check.

| Model | Precision | Recall | F1 | Value coverage | Unsupported returns |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 100% (23/23) | 100% (23/23) | 1.00 | 71.9% (23/32) | 0% (0/23) |
| Linear SVM | 100% (23/23) | 100% (23/23) | 1.00 | 71.9% (23/32) | 0% (0/23) |
| XGBoost | 100% (23/23) | 100% (23/23) | 1.00 | 71.9% (23/32) | 0% (0/23) |

The repository contains no reportable held-out human evaluation. The Phase 0 audit found zero eligible completed human-only labels in the installed legacy set. Synthetic scores do not measure clinical accuracy, generalization, or reviewer efficiency. [Model and data card](docs/MODEL_DATA_CARD.md) · [Phase 0 audit](docs/AUDIT.md)

## Privacy and limitations

- Use synthetic fixtures or report data approved for the research workflow. Keep PDFs, report text, source reviews, machine drafts, and trusted model artifacts in private, read-only input locations. New reviews, caches, models, and exports belong in the configured private working directories.
- Treat report text, quotes, rendered pages, identifiers, approval manifests, model artifacts, and downloaded exports as sensitive. Keep them out of Git, logs, screenshots, and issue reports. The reviewer runs on loopback by default. Reviewer names are self-entered. The app has no built-in authentication or role-based access.
- OCR and evidence matching depend on text quality, document layout, and phrasing. The closed-set classifiers cannot reliably supply values absent from their training labels. Evidence validation can withhold unsupported predictions. A human is responsible for accepting each field.
- The demo keeps case text and review state in session memory. The persistent reviewer saves reviewed text and decisions to disk. Both use local OCR. Use only trusted Joblib artifacts.

## Verification and contributing

```sh
.venv/bin/python scripts/validate_demo_data.py
make lint
make coverage
```

GitHub Actions runs lint, type checking, and tests on pushes and pull requests. The suite enforces 80% package coverage. When installed legacy reviews are available, it checks each JSON schema on a temporary copy. [Quality guide](docs/QUALITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Design decisions](docs/DECISIONS.md)

## License

Project code uses the [MIT License](LICENSE.md). Follow the approval and use terms for any external data or model artifacts you bring to the project. [Model and data card](docs/MODEL_DATA_CARD.md)
