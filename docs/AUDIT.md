# Phase 0 repository audit

Audit date 2026-11-29. Baseline `f978db0`, examined on `refactor/professional-product`.
Source paths and line numbers below refer to that baseline. Use
`git show f978db0:<path>` to inspect a file that moved during the refactor.

## Summary

- The persistent TCGA reviewer and the interactive research demo are separate Streamlit apps. They share the four-field abstraction scope but use different review records and validation rules.
- The persistent reviewer opens the entire draft queue before showing the selected report. It also rereads the selected PDF twice on page-review reruns. Cloud placeholders can turn these reads into downloads.
- The existing review writer uses atomic file replacement, but its revision check and replacement can race. The current directory holds one mutable file per report and cannot support independent parallel reviews.
- All 19 completed legacy reviews carry AI-assisted attribution. The current model comparison uses the same eight synthetic reports for training and scoring. There is no eligible human-only evaluation result.
- The README says the legacy TCGA downloader is disabled. The executable script still calls the GDC API and writes report text and heuristic annotations.

## Repository map

```text
.
├── app.py                          Interactive extraction and research demo
├── review_dataset.py               Persistent TCGA reviewer
├── src/                            18 Python modules, including __init__.py
├── scripts/                        Six preparation, training, and maintenance scripts
├── tests/                          16 pytest modules
├── docs/                           Reviewer guide and research material
├── Files/                          Tracked proposal and requirements documents
├── data/                           Tracked synthetic acceptance set and blank template
├── .streamlit/config.toml          Theme, telemetry opt-out, and upload limit
├── .agents/ and .claude/            Tracked links into a local Streamlit installation
├── requirements.txt               Broad Python dependency ranges
├── README.md                       Demo quickstart, architecture, and research limits
└── LICENSE.md                      Existing MIT license
```

Ignored workspace data includes raw PDFs under `Final dataset/` and `OncoExtractAI_Data/`, `outputs/dataset_audit/`, `outputs/dataset_preparation/`, `outputs/human_reviews/`, `outputs/pilot/`, and three local model artifacts under `models/`. The preparation tree contains 250 draft JSONs plus report-level text and Markdown and aggregate indexes. The apps load synthetic fixtures and model weights from the checkout. The persistent reviewer also reads repo-relative paths from draft records.

### Entry points

| Entry point | Current behavior |
| --- | --- |
| [`app.py`](../app.py) | Collects synthetic or approved uploaded/pasted inputs. Provides PDF verification, extraction, a model comparison, session review and audit, export, and synthetic evaluation. UI, HTML/CSS, navigation, callbacks, and session orchestration share a 3,406-line file. |
| [`review_dataset.py`](../review_dataset.py) | Opens the prepared TCGA queue, filters by cohort and review state, renders PDF pages and editable text, and saves field forms to one JSON per report. Machine suggestions are hidden by default. |
| [`scripts/prepare_review_dataset.py`](../scripts/prepare_review_dataset.py) | Reads the local PDF audit manifest. Extracts native text or runs Tesseract for flagged pages, produces unverified logistic-regression suggestions, and writes draft JSON, extracted text, and Markdown indexes. |
| [`scripts/prepare_tcga_lung_reports.py`](../scripts/prepare_tcga_lung_reports.py) | Queries GDC for cases and files, downloads and combines report content, then writes a local report JSON and a heuristic annotation CSV. The CLI supports case limits, projects, and output destinations. |
| [`scripts/train_ml_model.py`](../scripts/train_ml_model.py) | Trains all three model families or one selected family from bundled synthetic labels. Supports a seed and a single-family output override. |
| [`scripts/validate_demo_data.py`](../scripts/validate_demo_data.py) | Checks the eight synthetic scenarios, CSV/template shape, the four fields, synthetic markers, and evidence offsets. |
| [`scripts/add_stats_cards.py`](../scripts/add_stats_cards.py) | One-off literal replacement in `app.py`. Rewrites the file and prints success even when its target text is absent. |
| [`scripts/update_ui_design.py`](../scripts/update_ui_design.py) | One-off CSS replacement in `app.py`. Runs at import time and relies on script-text markers and the working directory. |

### Source modules

| Area | Modules and responsibilities |
| --- | --- |
| Inputs and OCR | `report_input.py` normalizes text, enforces input limits, and checks for obvious direct-identifier labels. `upload_processor.py` routes PDF, TXT, DOCX, and images. `pdf_processor.py` validates PDFs, prefers native text, selects pages for OCR, generates previews, and assembles accepted text. `ocr_service.py` wraps local Tesseract. `text_normalizer.py` records cleanup transformations. |
| Extraction and QA | `ml_model.py` trains, loads, and applies three families of TF-IDF classifiers. `extractor.py` supplies shared matching, regex, and evidence support. `workflow.py` orchestrates prediction, checks, and provenance. `evidence_validator.py` checks source support and offsets. `qa_detector.py` identifies documentation issues and review priority. `schemas.py` defines typed extraction, PDF, evidence, label, and metric contracts. |
| Review and display | `dataset_review.py` creates and saves legacy persistent review records and validates completion. `review_workflow.py` validates the demo's action-based decisions, snapshots, and audit events. `display.py` contains presentation labels and escaped evidence highlighting. |
| Metrics and export | `evaluation.py` checks matched cohorts and computes value, evidence, abstention, and referral metrics. `exporter.py` builds demo JSON and spreadsheet-safe CSV. `utils.py` loads synthetic fixtures and parses reference annotations. `__init__.py` identifies the package. |

The [reviewer guide](HUMAN_DATASET_REVIEW.md) describes single-session operation. The [report outline](FINAL_REPORT_OUTLINE.md), [presentation summary](PRESENTATION_SUMMARY.md), and tracked specifications reflect the demo/research scope. The README's session-memory and documentation-status descriptions apply to the demo workflow. The reviewer guide's reference to failed rule extraction predates the current logistic-regression draft generator.

## Legacy review contract

The persistent review uses the field keys `histologic_diagnosis`, `tumor_size`, `pathological_t_category`, and `pathological_n_category`. Status choices are `pending`, `supported`, `not_documented`, `cannot_be_assigned`, `negated`, `uncertain`, `conflicting`, and `manual_review_required`. pT and pN represent explicitly documented pathological categories. Cohort, size, and node counts cannot supply staging labels.

| Part | Legacy JSON shape |
| --- | --- |
| Review | `report_id`, `source_sha256`, `revision`, `status` (`in_progress` or `reviewed`), `eligible_for_training`, `pages`, `annotations`, `history`, optional `evidence` |
| Page | `text`, `verified`, `reviewer` |
| Annotation | `value`, `status`, `quote`, 1-based `page`, `notes` |
| History event | `time`, `reviewer`, `action`, `revision` |
| Evidence | Map keyed by field. Each value is an empty list or one span with `text`, `start_offset`, `end_offset`, and `page`. |

[Completion rules](../src/dataset_review.py#L61) require every page to be verified by a named reviewer. Every field must use an allowed resolved status. `supported` requires a value. `not_documented`, `negated`, and `conflicting` require a blank value. All statuses except `not_documented` require a quote. `conflicting` and `uncertain` require notes. A supplied quote must occur exactly once on the selected page. Offsets use the reviewed pages joined by two newlines, with zero-based start and end-exclusive end.

[Page edits](../src/dataset_review.py#L46) reset all annotation statuses to `pending`, retain entered values, quotes and notes, reopen the review, and clear evidence. Unverifying a page reopens the review and clears evidence while retaining annotation statuses. The demo's separate schemas include `superseded` and `unsupported`, require additional semantic checks, and impose stricter ground-truth requirements. For example, the persistent validator allows an `uncertain` field with quote and notes and a blank value, while [`GoldAnnotation`](../src/schemas.py#L705) requires a candidate value. Use an explicit label export adapter after adjudication.

## Safety and provenance findings

| Finding | Impact and source |
| --- | --- |
| Check-then-replace race | [`save_review`](../src/dataset_review.py#L25) reads the revision, writes a temporary file, then replaces the target with no lock around the read and replace. Two concurrent saves can both claim the same next revision. Failure can leave an orphan temporary file. The action history cannot reconstruct earlier snapshots. |
| Untrusted paths and broad reads | The reviewer trusts draft paths and report IDs, has no schema check before building the queue, and can follow paths outside configured roots. The app reads saved JSON and checks the PDF hash outside the action error handler. One missing, malformed, or inaccessible input can interrupt the queue. [Reviewer filesystem access](../review_dataset.py#L30) |
| Single mutable review per report | A filename keyed only by report ID provides no independent reviewer lane or adjudication output. The entered name is self-asserted. The progress indicator counts all reviewed JSONs, including AI-assisted and any orphan reviews, against the draft count. [Queue and save path](../review_dataset.py#L34) |
| Completion is insufficient for provenance | The 24 existing records comprise 19 complete and five in progress. All have `eligible_for_training=false`. Of the completed records, 18 have only AI-assisted attribution and one has mixed attribution with a different final author. Examining only the last event would admit that mixed record. Eligibility requires affirmative human provenance and a review of the full relevant history. |
| Preparation can modify existing artifacts | Preparation checks the source digest on a cache hit, then rewrites `draft.json` during index generation. It writes outputs in place, duplicates sensitive evidence in Markdown, and saves OCR fallback errors in the same cache. Avoid running the existing preparation command against protected paths. [Cache hit](../scripts/prepare_review_dataset.py#L25) · [Draft rewrite](../scripts/prepare_review_dataset.py#L117) |
| Downloader and heuristic labels | The GDC script makes live requests, logs case and file IDs, and writes raw text and a heuristic CSV with `gold_*` columns. Its first-match logic can select an earlier or conflicting statement. Size normalization can lose the literal source offset, and the nodal heuristic marks explicit pNX as `supported`. [CLI](../scripts/prepare_tcga_lung_reports.py#L390) · [Heuristic labels](../scripts/prepare_tcga_lung_reports.py#L256) |
| Sensitive storage and logs | Report text appears in drafts, corrected pages, evidence quotes, downloaded review JSON, and potential error details. Some evidence-validation messages include source fragments. The app has no authentication or network bind default in project config. [PDF download](../review_dataset.py#L94) · [Evidence diagnostics](../src/evidence_validator.py#L81) · [Streamlit config](../.streamlit/config.toml#L38) |
| Artifact and Git boundaries | The baseline and seven commits reachable from local refs contain no tracked PDFs, known raw/processed data roots, review/draft output paths, or weights. The tracked demo data and Office project documents are existing assets. Ignore rules cover known roots, PDFs, and `models/*.joblib`, and leave paths such as arbitrary data exports, alternate model extensions, and credential filenames uncovered. Joblib loads pickle-backed artifacts before checking their format. [Ignore rules](../.gitignore#L21) · [Model loading](../src/ml_model.py#L282) |

## Performance and reproducibility

- [`read_draft`](../review_dataset.py#L19) caches full payloads. The queue still globs all drafts, stats each file, asks Streamlit for every full draft, and reloads every saved review JSON on reruns. On cache hits, Streamlit deserializes the cached data. Queue filters need only report ID, cohort, completion, and a special-attention flag. The selected report is then fetched again, and the fallback `new_review(draft)` is built even when a saved review exists.
- [PDF handling](../review_dataset.py#L74) reads the selected PDF in full to recompute its hash on every rerun, reads it again to register the download, and opens it separately on a page-preview cache miss. The annotations expander builds full page text even while collapsed.
- Filesystem metadata initially showed 249 of 250 primary PDFs, 195 of 252 preparation JSONs, and all three model artifacts as cloud placeholders. Availability changed during the audit. A full draft scan was interrupted during a file read. A later queue-only probe on disposable copies of the 163 then-resident drafts and all 24 reviews took about 100 ms with a cold cache and a 16 ms median over five warm scans. It excluded PDF access, browser rendering, and cloud download time, so it is a local reference point for the queue loop.
- The [batch preparer](../scripts/prepare_review_dataset.py#L105) fans out through a thread pool, retains full text and draft payloads until summary generation, and uses ordered results so slow inputs can delay progress updates. PyMuPDF documents that its API should use process-based parallelism. [PyMuPDF multiprocessing guidance](https://pymupdf.readthedocs.io/en/latest/recipes-multiprocessing.html)
- The demo, batch preparer, and downloader have different OCR and extraction routes. The batch path uses audit flags, Tesseract PSM 3, and a 120-second timeout. The demo uses a text-quality heuristic, configurable OCR options, and a different default PSM. It can rediscover Tesseract languages for every OCR page and lacks an explicit OCR timeout and rendered-pixel cap. The downloader uses optional `pypdf` without OCR. [Demo PDF processor](../src/pdf_processor.py#L122) · [Tesseract adapter](../src/ocr_service.py#L15) · [Downloader PDF reader](../scripts/prepare_tcga_lung_reports.py#L212)
- The draft cache key considers PDF contents alone. OCR changes, options, model versions, and schema changes do not invalidate it. The demo caches models by file metadata but rereads and hashes source code and the artifact for every extraction. Loading and fingerprinting are separate operations, so replacing an artifact between them can misattribute the prediction. [Model cache](../src/ml_model.py#L769) · [Fingerprint](../src/workflow.py#L25)
- Training already sets estimator seeds and uses a single XGBoost worker. The default data are synthetic and the demo runs all three models against the same eight reports used to train them. Incomplete training joins can silently omit examples. There is no patient/case-group holdout or deployable human-only metrics report and confusion matrix. The current evaluator already computes per-field precision, recall, and F1. [Training](../src/ml_model.py#L140) · [Demo evaluation](../app.py#L2807) · [Metrics](../src/evaluation.py#L297)
- A synthetic regression probe confirmed `1.23 cm` and `12.3 cm` compare equal. The evaluator strips punctuation before checking numeric equality. Existing decimal comparison coverage misses this collision. [Value comparison](../src/evaluation.py#L271) · [Existing test](../tests/test_evaluation_metrics.py#L431)

## Maintenance and verification gaps

- Retire the two UI-only source-rewriting scripts once compatibility callers are checked. Other cleanup candidates with no repository callers include `_raise_priority` and its `PRIORITY_ORDER`, `SPECIAL_LABELS`, and the empty `Evaluator.__init__`.
- Similar logic exists for TNM matching in extraction, schemas, and QA, and for annotation validation in schema parsing and the demo fixture checker. Evidence-context logic has different scope rules. Capture those differences in tests before sharing implementations.
- Replace repo-relative or working-directory-relative locations in the reviewer, preparation and downloading scripts, synthetic loaders, training defaults, and model loader with a typed configuration. The old PDF path references need a legacy resolver. The review and preparation scripts also rely on checkout imports or editing `sys.path`.
- [`requirements.txt`](../requirements.txt) uses broad ranges and includes pytest alongside runtime dependencies. The local environment happens to provide `pypdf`, which the downloader uses without declaring it. Tesseract and language data are system dependencies. The README's Python 3.10 minimum does not reproduce the installed versions of Streamlit or XGBoost, which declare Python 3.11 and 3.12 minima respectively. The tracked skill links assume a Python 3.13 virtual environment layout.
- The repo has no package metadata, reproducible dependency lock, configured formatter/linter/type checker, pre-commit hooks, secret scanning, or CI. Print statements are concentrated in scripts. Structured logging should report stage, counts, elapsed time, and sanitized error codes.
- Existing tests exercise synthetic extraction, page OCR, the demo UI, evidence validation, reviewer actions, and exports. Five tests cover selected legacy completion and sequential save cases. The suite lacks persistent-review app coverage, concurrent revision and write-failure recovery tests, installed legacy schema checks, mixed AI attribution tests, and adjudication/export tests. Some demo tests read ignored model artifacts by their default paths, so a clean checkout needs isolated synthetic model fixtures.
- The persistent UI has no autosave or unsaved-edit guard, a single generic stale-save error, and no independent reviewer comparison. Its status and attachment controls need per-case error states and explicit saved/revision feedback. The demo already has keyboard shortcuts and field-level decision tooling that can inform the persistent app.

### Baseline checks

| Check | Result |
| --- | --- |
| `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider` | 176 passed, nine subtests passed, and five PyMuPDF SWIG deprecation warnings. This used the existing local environment and model inputs. |
| `.venv/bin/python scripts/validate_demo_data.py` | Validated eight synthetic scenarios, 32 annotations, exact evidence offsets, and the template. |
| Persistent reviewer AppTest | Ran a copied app script against an in-memory-generated synthetic PDF saved to a temporary directory. Page verification advanced to field annotation and completion saved revision 2 in temporary storage. |
| Legacy record read and completion | All 24 copied legacy JSONs satisfied the inspected shape and status contract. All 19 completed records reproduced their stored evidence using the existing validator. |

## Ranked fixes

| Rank | Impact | Fix | Phase |
| --- | --- | --- | --- |
| 1 | Prevent existing data loss | Give protected PDFs, drafts, reviews, datasets, and models read-only input roots. Configure separate writable review and pipeline locations and document controlled copies. | 1–2 |
| 2 | Prevent invalid ground truth | Require affirmative human provenance and exclude AI-assisted and mixed attribution from evaluation. Keep an explicit adjudication and label-export gate. | 2–3 |
| 3 | Prevent lost concurrent edits | Put all review I/O behind a service. Lock the revision check and atomic write together and preserve work on stale edits or write failure. | 2–3 |
| 4 | Preserve review compatibility | Formalize the legacy reader with unchanged field and completion semantics. Verify it against a copy of the full installed corpus before Phase 1 sign-off. | 1, 4 |
| 5 | Prevent accidental clinical-data disclosure | Expand ignore coverage, use redacted logs, confine paths to approved roots, and keep localhost as the normal launch default. | 1–2 |
| 6 | Prevent uncontrolled input and false labels | Quarantine the legacy downloader and its heuristic `gold_*` outputs from review, training, and evaluation. | 1–2 |
| 7 | Reduce review wait times | Cache the queue metadata and only open the selected report, page, and download on demand. Isolate individual data errors. | 2–3 |
| 8 | Make evaluation trustworthy | Split approved human labels by case with fixed seeds and a recorded manifest. Fix numeric scoring and write per-field metrics and confusion matrices. | 2 |
| 9 | Make runs resumable | Define Typer stages with stage receipts and keys that include source content, config, model, and schema versions. Write atomically and make failures retryable. | 2 |
| 10 | Preserve source quality and provenance | Consolidate OCR on one tested adapter, use a bounded process model if parallelized, and record page-level methods and controlled fallbacks. | 2 |
| 11 | Make the codebase maintainable | Add the installable `oncoextract` package, typed settings, and compatibility entry points. Remove superseded maintenance scripts. | 1 |
| 12 | Make a clean setup reproducible | Lock runtime and development dependencies, document native OCR dependencies, and add local checks and CI using isolated synthetic fixtures. | 1, 4 |
| 13 | Prevent data entry loss | Make save state and validation visible next to the page and field controls. Add targeted keyboard interactions and preserve edits through navigation and stale revisions. | 3 |
| 14 | Support independent adjudication | Compare both reviewers' answers and evidence by field, record the adjudicator's decisions, and export final validated labels with provenance. | 3 |
| 15 | Document and prove end-to-end operation | Cover compatibility, races, write failures, extraction regexes, and app behavior. Provide mounted-data container deployment, reviewer instructions, and clearly labeled study results. | 4–5 |
