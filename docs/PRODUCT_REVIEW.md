# Product and repository review

The December 1, 2026 review started from `1ae6da7`, the company extraction prototype on `Stage1-sandy`. The product wraps existing document, extraction, verification, and subscription services. The research pipeline, dataset reviewer, and synthetic demo serve separate workflows and have their own entry points.

## What the project does

| Area | Main locations | Behavior |
| --- | --- | --- |
| Company extraction | `apps/web_app/`, `apps/product_app/`, `src/oncoextract/product/` | Prepare a report, verify its source, select one model, review the four evidence-backed answers, and export the result. SQLite records workspace accounts, subscription state, and run credits. The browser product and local Streamlit entry point share the Python services. |
| Document input | `src/oncoextract/io/`, `src/oncoextract/ocr/` | Validate uploads and report text. PyMuPDF extracts native text and renders PDF pages. Tesseract transcribes scanned pages and images. Corrected, verified PDF pages supply the authoritative text and page offsets. |
| Models and evidence | `src/oncoextract/models/`, `src/oncoextract/extraction/`, `src/oncoextract/schemas.py` | Use character n-gram TF-IDF and a closed-set estimator for each field. The families are logistic regression, Linear SVM, and XGBoost. Shared code checks literal evidence, flags unsupported or conflicting predictions, and validates the result schema. The pT and pN categories come from documented text. |
| Research pipeline | `src/oncoextract/cli.py`, `src/oncoextract/pipeline/`, `src/oncoextract/evaluation/` | Cache audited OCR and draft stages, index the review queue, and compare models on a case-grouped holdout with explicit human label approval. Export aggregate metrics with provenance. |
| Persistent dataset review | `review_dataset.py`, `apps/review_app/`, `src/oncoextract/review/` | Open legacy machine drafts and PDFs with separate writable review overlays. Save field and page edits with revision checks. Support independent reviewer lanes, adjudication, and final human label exports. |
| Synthetic research demo | `app.py`, `apps/demo_app/`, `data/` | Explore bundled synthetic cases, compare all models, and run in-sample workflow checks. Fixtures and their reference annotations support automated tests. |

The company workflow reuses the same report validation, immutable model manifest, extraction, answer review, and export functions. `ProductRuntime` verifies pinned artifact digests before deserializing model files. It reserves credits through `ProductStore`, releases credits on extraction failure, and records successful runs without storing report text in the account database. Stripe test-mode checkout and signed webhook reconciliation keep payment processing in Stripe and update the workspace entitlement in the account service.

The model families, field meaning, verification rules, legacy JSON formats, and evaluation definitions belong to the Python core. The redesigned product provides a browser interface to those functions. The [model and data card](MODEL_DATA_CARD.md) explains training and evaluation constraints. The private benchmark has zero tumor-size F1 for all three configured models. Source verification remains part of the workflow for each extracted field.

## Cleanup decisions

- Removed `apps/demo_app/streamlit_app.py` and `apps/review_app/streamlit_app.py`. These launchers only forwarded to the same `main()` functions as the documented root commands. No tracked caller, test, or deployment used them.
- Removed the duplicate `.claude/skills/developing-with-streamlit` symlink. The `.agents` entry points to the same skill in the local Streamlit installation.
- Retained the root launchers and `src.*` import shims. The test suite and existing launch commands exercise these compatibility paths.
- Retained distinct proposal and requirements documents under `Files/`, historical audit and research notes under `docs/`, and the four maintenance scripts. These serve project history, research maintenance, or fixture validation. The application build contexts use allowlists to ship the components each app needs.

The local data inventory used filenames and file metadata only. The workspace has 250 primary PDFs, 20 alternate PDFs, 24 original review JSONs, machine draft and audit outputs, and three ignored model artifacts under `models/`. These input locations stay read-only. Synthetic fixtures, the blank annotation template, and the model directory placeholder are the intentional tracked exceptions. The protected source and generated output files stay outside the deployable product image.

## Hosting boundary

The company browser app is the deployable service. The local research applications retain their separate launchers and private mounts. Hosting needs an operator-supplied origin, a trusted artifact manifest, and an appropriate account-state path. Free hosting can support a synthetic demonstration. A company deployment needs durable account storage, approved report handling, and model validation for its intended use. See the [hosting guide](HOSTING.md) for setup and provider limits.

The project uses MIT for its own code. PyMuPDF and MuPDF are available under AGPL and commercial terms. Confirm the applicable PDF dependency license for the intended distribution and hosting model. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)
