# Local pipeline

Install Python 3.13, Tesseract, and the locked project dependencies using `make setup`. Run the commands from the project root or activate the installed environment and use `oncoextract`. Configure private input and working paths before using approved report files. [Configuration guide](../configs/README.md)

## Prepare reports for review

```bash
.venv/bin/oncoextract ocr
.venv/bin/oncoextract extract
.venv/bin/oncoextract draft
make run-app
```

`make run-pipeline` runs `draft`, which uses the cached results of prerequisite stages or computes them when needed.

| Stage | Inputs and output |
| --- | --- |
| `ocr` | Reads the configured audit manifest and source PDFs. Extracts native text and runs local OCR for the audit-flagged pages. Saves page text and offsets in the working cache. |
| `extract` | Uses the OCR result, the configured logistic regression artifact, and the existing evidence and QA rules. Caches unverified predictions and their provenance. |
| `draft` | Publishes one legacy-compatible draft JSON per report into the configured new draft directory. The reviewer discovers these alongside existing drafts. |

For batch preparation, set `ONCOEXTRACT_AUDIT_MANIFEST`, the PDF source roots, and the working directories as appropriate. The audit JSON must have a top-level `reports` list. Each report has `path`, `dataset` (`LUAD` or `LUSC`), `case`, and `pages` with one Boolean `needs_ocr_review` flag per PDF page. See the configuration guide for portable PDF references.

Progress logs go to standard error. The final JSON summary on standard output counts processed, cached, and failed reports. A failing report yields a sanitized reason, while successful receipts are available to subsequent runs. Rerun after correcting inaccessible inputs or processing failures. If a new draft differs from an existing draft in the working directory, choose a fresh `ONCOEXTRACT_DRAFT_OUTPUT_DIR` for that batch.

If the summary reports `model_unavailable`, configure `ONCOEXTRACT_MODEL_DIR` with a compatible trusted logistic regression artifact. For a synthetic demonstration, create one with `.venv/bin/python scripts/train_ml_model.py --method ml`. Successful OCR receipts are available when the model becomes available.

## Approve labels for a model study

A model study requires an operator-approved manifest of completed review snapshots. Approve only a review whose field answers and verified pages were produced by people. Use the same `case_id` for every report from that case so the holdout keeps the case together. Each entry identifies the report and cohort, attests to human authorship, and pins the exact SHA-256 of the saved review JSON. Approve the new bytes after a revision changes. Keep the manifest in private storage.

```json
{
  "schema_version": 1,
  "reviews": [
    {
      "report_id": "EXAMPLE-REPORT-ID",
      "case_id": "EXAMPLE-CASE-ID",
      "cohort": "LUAD",
      "review_sha256": "<SHA-256 of the exact saved JSON bytes>",
      "human_attested": true
    }
  ]
}
```

Use the working snapshot when available. The review service otherwise uses the existing source snapshot. The study checks the pinned bytes, completion rules, evidence, and attribution. It rejects `Sandy (AI-assisted)` attribution found anywhere in the relevant page verification or revision history, including mixed-authorship cases with a human final reviewer. Leave AI-assisted records available for review workflow and exclude them from the approval manifest.

For a study of final adjudicated snapshots, point `ONCOEXTRACT_LEGACY_REVIEW_DIR` at the configured adjudication directory and `ONCOEXTRACT_REVIEW_DIR` at an empty working review directory for that invocation. Approve and hash the individual final snapshot files. The reviewer app's aggregate label download is a separate export of field decisions, coordinates, and provenance. [Adjudication workflow](HUMAN_DATASET_REVIEW.md#adjudicate-independent-reviews)

## Train, compare, evaluate, and export

```bash
.venv/bin/oncoextract train --labels /private/path/approved-reviews.json
.venv/bin/oncoextract compare --labels /private/path/approved-reviews.json
.venv/bin/oncoextract evaluate --labels /private/path/approved-reviews.json
.venv/bin/oncoextract export --labels /private/path/approved-reviews.json
```

Alternatively set `ONCOEXTRACT_HUMAN_LABELS_MANIFEST` once. The commands use `ONCOEXTRACT_SEED` and `ONCOEXTRACT_TEST_FRACTION` for a repeatable split by case. Logistic regression, Linear SVM, and XGBoost share that split. Each command can compute its prerequisites. Rerunning the same inputs and options reuses the run's cached work.

| Stage | Output |
| --- | --- |
| `train` | Three model artifacts and their digests under `<cache>/studies/<run ID>/models/`. |
| `compare` | Per-model held-out aggregate checkpoints under `<cache>/studies/<run ID>/comparison/`. |
| `evaluate` | `metrics.json`, `metrics.csv`, `confusion_matrix.csv`, `report.md`, and `run_manifest.json` under `<evaluation>/<run ID>/`. |
| `export` | The aggregate evaluation bundle under `<evaluation>/exports/<run ID>/`. |

Per-field precision, recall, and F1 measure correct retrieval of nonempty reviewed values. A wrong nonempty value counts as both a false positive and a false negative. Measurements compare by exact decimal magnitude, including equivalent centimetre and millimetre values. The confusion matrices count documentation statuses for each model and field. Treat working files as private. The synthetic demo and its illustrative checks are available from the independent demo entry point.

The legacy cohort contains zero approved human-only completed labels as of the Phase 0 audit. Generate study reports after independently completed human reviews are available and approved.
