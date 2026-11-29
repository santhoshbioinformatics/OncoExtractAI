# OncoExtractSI

OncoExtractSI is a local, evidence-grounded review assistant for abstracting four variables from lung pathology text: histologic diagnosis, tumor size, pathological T category, and pathological N category. Its three local supervised models pair TF-IDF text features with logistic regression, Linear SVM, or XGBoost. Each classifier supplies its own predictions. Shared evidence validation checks exact source support, abstention, documentation issues, and manual-review needs; standalone rule-based extraction models have been removed.

> **Research prototype — not for diagnosis, treatment, staging decisions, or clinical use.** The bundled demonstration reports are wholly synthetic and contain no real patient data. Evaluation results derived from them must be labeled **Illustrative synthetic results**.

## Quick start

Use Python 3.13 and local Tesseract OCR. On macOS, install Tesseract and
XGBoost's OpenMP runtime with `brew install tesseract libomp`. On Ubuntu,
install Tesseract with `sudo apt install tesseract-ocr`.

```bash
make setup
make run-app
```

After setup, activate the environment and run `pre-commit install` to enable
local lint, formatting, type checking, and secret scanning before commits.

The persistent reviewer opens at http://127.0.0.1:8501. It discovers prepared
reports from the configured draft directories. For batch preparation, set the
PDF and audit-manifest paths, then run `make run-pipeline`.
[Local configuration](configs/README.md) · [Reviewer guide](docs/HUMAN_DATASET_REVIEW.md) · [Pipeline guide](docs/PIPELINE.md)

Use `.venv/bin/oncoextract index` to populate attention flags for installed
drafts. The review workspace supports independent reviewer lanes, side-by-side
adjudication, and a downloadable export of finalized human labels.

To run the interactive synthetic research demo:

```bash
.venv/bin/python scripts/train_ml_model.py
.venv/bin/python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8503
```

The training script creates new artifacts under the configured model output
directory. Existing artifacts in `models/` are discovered automatically. On
macOS, use `make setup VENV=/absolute/path/to/venv` to keep the environment
outside a cloud-synced checkout, and use the same `VENV` value for subsequent
Make targets.

Authentication is intentionally disabled for the current local research prototype.
Run it only on a trusted machine or protected network; do not expose the Streamlit
server directly to the public internet. Add organization-managed authentication
before deployment or use with approved non-synthetic text.

## Interactive demo workflow

Completed reviews retain field-level provenance: extraction method and a hash-based
implementation version, the SHA-256 source report digest, extraction/review timestamps,
session-entered reviewer identity, original and corrected values, exact evidence offsets,
and the review reason. Authentication is currently disabled, so reviewer identities are
explicitly labeled unverified in the interface and exports.

1. Add a bundled synthetic report, approved text, or an approved document. Limits are
   PDF 25 MB/100 pages, TXT 500 KB, DOCX 10 MB, and JPG/PNG 15 MB/40 megapixels.
2. For PDFs, verify every page in the split OCR & text review. Native PDF text is preferred;
   poor pages fall back to local Tesseract OCR. Abstraction remains locked until every page is accepted.
3. Work through the filterable review queue by status, priority, method, and session-only assignment.
4. Select logistic regression, Linear SVM, or XGBoost and run extraction on the accepted authoritative text. Use Comparison to run all three models.
5. Review exception fields first in the split-screen report and decision workspace.
6. Accept, correct, reject, or flag each field; drafts autosave within the current session.
7. Complete the review, then export the full session or one reviewed case as JSON or CSV.

PDF bytes, rendered page images, extracted text, and reviewer corrections are kept only
in Streamlit session memory. The app does not infer metadata from filenames and does not
send OCR content to a remote service. Clear or discard a document when finished, close the
browser session on a shared workstation, and do not commit document artifacts.

The PDF reviewer opens the first poor or review-recommended page, shows page-level status,
and advances after each acceptance. Blank or separator pages can be explicitly excluded.
The final acceptance continues directly to abstraction. Advanced local OCR controls include
installed Tesseract languages, automatic orientation, layout modes for automatic,
multi-column, uniform-block, or sparse text, manual 90-degree rotation, and adjustable
preview resolution. OCR retries preserve reviewer corrections but require the affected text
to be verified again. The displayed percentage is a heuristic **text quality score**, not a
calibrated OCR confidence estimate.

The empty workspace offers a one-click synthetic example and describes the next useful
action at each stage. In Human Review, keyboard shortcuts support `A` accept, `C`
correct, `F` flag, `J`/`K` next or previous field, `E` evidence focus, and
`Cmd/Ctrl + Enter` complete review. Letter shortcuts are suppressed while typing.

Synthetic evaluation and **Model details — demo/unvalidated** are kept under the separate
**Research tools** sidebar section so they do not compete with daily review. Because
authentication is disabled, that section is only organizational in the local prototype;
enforce authenticated role-based access before deployment.

The three models are currently trained only on the eight bundled synthetic reports. They are demo/unvalidated supervised classifiers, not clinically validated models. Deterministic evidence validation and QA checks are designed to abstain or request manual review when the report cannot support a reliable value. A human reviewer remains responsible for every accepted abstraction.

## Clinical and evidence guardrails

- `pN0`, `pNX`, and `not_documented` are distinct states. `pN0` requires an explicitly documented category; `pNX` is retained as the explicit value while its status is `cannot_be_assigned`; `not_documented` means no pN value is present.
- The extractor must never calculate or infer pT or pN from tumor measurements, node counts, or other findings. It may return a category only when that category is explicitly stated in the report.
- Evidence must be an exact substring of the submitted report. Character offsets use a zero-based, end-exclusive interval: `report_text[start_offset:end_offset]`.
- A revised or amended result takes precedence only when the report explicitly says that it supersedes the earlier result.
- Missing, contradictory, provisional, or insufficient evidence leads to abstention or manual review rather than a fabricated conclusion.
- Confidence values, evidence, clinical conclusions, and evaluation results must never be invented or presented as calibrated unless their method is documented and validated.

Supported documentation statuses are `supported`, `not_documented`, `cannot_be_assigned`, `negated`, `uncertain`, `conflicting`, `superseded`, `unsupported`, and `manual_review_required`.

## Synthetic acceptance set

[`data/synthetic_reports.json`](data/synthetic_reports.json) contains eight visibly watermarked reports. Every report has `is_synthetic: true`, a `SYN-` identifier, no patient name or medical-record number, and one primary QA scenario.

| Report | Scenario |
| --- | --- |
| `SYN-LUAD-001` | Complete, supported abstraction |
| `SYN-LUSC-002` | No nodes submitted; pN cannot be assigned |
| `SYN-LUAD-003` | pN truly not documented |
| `SYN-LUSC-004` | Explicit pNX retained as `pNX` |
| `SYN-LUAD-005` | Explicit addendum superseding preliminary size and pT |
| `SYN-LUSC-006` | Unresolved conflicting size, pT, and pN |
| `SYN-LUAD-007` | Uncertain diagnosis/size and provisional pT |
| `SYN-LUSC-008` | Explicitly negated malignancy |

The reports are a small functional acceptance set, not a representative clinical cohort and not evidence of real-world performance. Their pT labels are synthetic statements reviewed for internal clinical plausibility; the software copies explicitly stated categories and does not derive them from size. The fixture terminology follows the [CAP lung resection protocol](https://documents.cap.org/protocols/cp-thorax-lung-resection-20-4101.pdf) and [IASLC eighth-edition staging summary](https://www.iaslc.org/research-education/publications-resources-guidelines/summary-8th-edition-tnm-classification).

Reference annotations live in [`data/sample_gold_annotations.csv`](data/sample_gold_annotations.csv). They contain exactly four unique rows per report. Every populated evidence span has exact offsets; `not_documented` rows intentionally abstain without an evidence span. Validate the JSON, CSV shape, scenario coverage, synthetic watermark, pN distinctions, and every populated evidence slice with:

```bash
python scripts/validate_demo_data.py
```

## Evaluation

Run the human-reviewed study with `.venv/bin/oncoextract evaluate --labels <manifest>`.
It requires an approved set of complete human reviews. The CLI holds out entire
cases and writes the three-model report and metrics to the configured evaluation
directory. The [pipeline guide](docs/PIPELINE.md) describes approvals and exports.

### Interactive demo checks

The dashboard compares logistic regression, Linear SVM, and XGBoost against the same synthetic reference annotations. These eight handcrafted reports (32 fields) are also used for model training, so the displayed scores are in-sample checks useful for regression testing and workflow demonstration only. They are not held-out validation results. They are not estimates of clinical accuracy, should not be generalized beyond these fixtures, and should always display the label **Illustrative synthetic results** with their denominators.

The same page reports session-based reviewer-efficiency measures after reviews are
completed: median review time per report, field acceptance and correction rates,
reviewer disagreement actions, clarification returns, and reviews completed without
editing. Timing begins with the first changed reviewer decision and ends at completion.
These workflow measures are descriptive and are not clinical-performance claims.

The primary research metric is the unsupported extraction rate:

```text
non-abstained returned values without valid exact evidence
---------------------------------------------------------
              all non-abstained returned values
```

Secondary checks should report exact value match, documentation-status accuracy, exact evidence-and-offset validity, appropriate abstention, coverage, and manual-review referral with transparent numerators and denominators. Do not interpret schema validity or referral volume alone as clinical correctness.

Rates with a zero denominator are displayed and exported as `N/A`, never as a fabricated 0%. Referral precision and sensitivity use the report-level gold review label (`any` field marked for review) and are reported separately from raw referral volume.

## Architecture

```text
review_dataset.py              Persistent reviewer launcher
app.py                         Interactive research demo launcher
apps/review_app/               Persistent review UI
apps/demo_app/                 Research demo and session workflow
src/oncoextract/config.py      Typed settings for inputs and working paths
src/oncoextract/schemas.py     Extraction, evidence, QA, and review schemas
src/oncoextract/io/            Input normalization and upload handling
src/oncoextract/ocr/           PDF rendering, native extraction, and Tesseract OCR
src/oncoextract/extraction/    Evidence validation, extraction workflow, and QA
src/oncoextract/models/        TF-IDF + logistic regression, Linear SVM, and XGBoost
src/oncoextract/evaluation/    Evaluation and safe JSON/CSV exports
src/oncoextract/review/        Legacy review records, demo workflow, and evidence display
src/oncoextract/utils/         Synthetic fixture and reference-annotation loading
data/synthetic_reports.json    Synthetic demonstration reports
data/sample_gold_annotations.csv
models/                        Read-only location for existing trusted joblib artifacts
scripts/validate_demo_data.py  Fixture and annotation integrity check
scripts/train_ml_model.py      Train/save all three local ML models
tests/                         Unit tests
outputs/                       Existing artifacts, ignored by version control
```

UI, extraction logic, evidence validation, QA detection, review state, evaluation, and export are separated by module. Structured extraction output is validated before display; deterministic evidence validation is an additional gate rather than a substitute for human review.

### Three supervised models — demo/unvalidated

The three model paths in [`src/oncoextract/models/ml_model.py`](src/oncoextract/models/ml_model.py) are local supervised classifiers trained on the eight bundled synthetic reports:

| Method ID | Model | Artifact filename |
| --- | --- | --- |
| `ml` | TF-IDF + logistic regression | `pathology_ml_extractor.joblib` |
| `svm` | TF-IDF + Linear SVM | `pathology_svm_extractor.joblib` |
| `xgboost` | TF-IDF + XGBoost | `pathology_xgboost_extractor.joblib` |

Each model learns a separate classifier for each of the four fields from report text and gold annotations. Character n-gram TF-IDF supplies the input features. The `ml` identifier remains assigned to logistic regression for audit compatibility.

1. The selected classifier predicts a known field value or documentation-state label.
2. Literal-evidence helpers locate support for that prediction in the original report. They do not supply an alternative answer when a classifier prediction fails.
3. Unanchored predictions are withheld. Previously unseen measurements and labels may require manual review because these are closed-set classifiers, not sequence-labeling extractors.
4. Exact-evidence validation and documentation QA run for every model. They retain source offsets, flag conflicts or uncertainty, and refuse invented pT/pN categories.
5. Linear SVM decision margins are not calibrated probabilities. Model scores must not be interpreted as validated clinical confidence.

Train three new models from the bundled synthetic gold set:

```bash
.venv/bin/python scripts/train_ml_model.py
```

To train one model, use `--method ml`, `--method svm`, or `--method xgboost`.
Choose a fresh output directory for another run.

```bash
ONCOEXTRACT_MODEL_OUTPUT_DIR="$HOME/.local/share/oncoextract/next-model-run" \
  .venv/bin/python scripts/train_ml_model.py --method svm
```

Application use never trains models automatically. Missing, incompatible, or outdated artifacts fail safely and direct the developer to retrain. The bundled evaluation uses the training fixtures and must remain labeled **Illustrative synthetic results**; it provides no estimate of generalization or clinical performance.

## Verification

Run the checks supported by this repository from its root:

```bash
.venv/bin/python scripts/validate_demo_data.py
make lint
make coverage
```

The [quality and container guide](docs/QUALITY.md) covers the legacy schema test,
GitHub Actions, and the Docker Compose deployment.

Then start Streamlit and manually verify report entry, each of the three models, the three-model comparison, evidence navigation, documentation issues, review actions, audit history, and JSON/CSV downloads at desktop and mobile widths. Confirm the model details page labels every model as demo/unvalidated while it is trained only on synthetic examples. Do not report a command or visual check as passing unless it was actually run.

## Privacy and scope

- Use only the bundled synthetic fixtures or reports explicitly approved for the local research workflow.
- Do not commit or redistribute raw clinical text, direct identifiers, TCGA participant barcodes, local exports, or review notes.
- This prototype is not a HIPAA-compliant storage, access-control, or audit system. Review browser downloads and local output files before sharing them.
- NGS, radiology, prognosis, treatment recommendations, EHR integration, patient-facing use, and automated clinical staging are out of scope.

Local data paths and generated outputs are ignored by [`.gitignore`](.gitignore).
The legacy GDC acquisition command exits by default. Its explicit
`--allow-download` mode writes report text and heuristic draft suggestions to
the configured external dataset output. Keep those outputs private. The
three files listed in [`data/README.md`](data/README.md) are the bundled fixtures.

## Limitations and next milestone

- All three supervised models are trained on only eight synthetic reports and have no clinical validation.
- Closed-set classifiers cannot reliably return values absent from their training labels; evidence checks withhold unanchored guesses and manual correction remains necessary.
- Shared evidence-support checks remain sensitive to wording and section structure.
- Synthetic evaluation reuses training reports and must not be interpreted as independent model validation.
- The eight-report synthetic set has no independent annotator, adjudication, inter-rater reliability, or external validation.
- Review state and exports are prototype-grade and require further security and provenance work before use with approved non-synthetic text.
- No clinical performance, efficiency benefit, or safety claim has been established.

The recommended next milestone is a blinded evaluation on a larger, independently annotated, approved dataset with two-reviewer adjudication, strict provenance, prespecified metrics, and measured reviewer time—while preserving the same evidence and abstention gates.
