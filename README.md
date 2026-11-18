# OncoExtractSI

OncoExtractSI is a local, evidence-grounded review assistant for abstracting four variables from lung pathology text: histologic diagnosis, tumor size, pathological T category, and pathological N category. Its three local supervised models pair TF-IDF text features with logistic regression, Linear SVM, or XGBoost. Each classifier supplies its own predictions. Shared evidence validation checks exact source support, abstention, documentation issues, and manual-review needs; standalone rule-based extraction models have been removed.

> **Research prototype — not for diagnosis, treatment, staging decisions, or clinical use.** The bundled demonstration reports are wholly synthetic and contain no real patient data. Evaluation results derived from them must be labeled **Illustrative synthetic results**.

## Quick start

Prerequisites: Python 3.10 or newer and local Tesseract OCR. On macOS install
Tesseract with `brew install tesseract`; on Ubuntu use
`sudo apt install tesseract-ocr`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/train_ml_model.py
python -m streamlit run app.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

On this Mac, `.venv` links to `~/.venvs/oncoextractai-qa-py313`, outside
cloud-synced Documents. Keep that external environment local so Python packages
cannot be offloaded into cloud placeholders. The original environment is
preserved under the ignored `venv/` backup directory. Existing activation and
`.venv/bin/python` commands still work. VS Code defaults to the external
interpreter directly and restricts environment discovery to that location.
If VS Code retains stale state, select `~/.venvs/oncoextractai-qa-py313/bin/python`
using **Python: Select Interpreter**, then reload the project window.

Authentication is intentionally disabled for the current local research prototype.
Run it only on a trusted machine or protected network; do not expose the Streamlit
server directly to the public internet. Add organization-managed authentication
before deployment or use with approved non-synthetic text.

## Review workflow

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
app.py                         Streamlit workspace and review flow
src/schemas.py                 Validated extraction, evidence, QA, and review models
src/report_input.py            Input normalization, validation, and direct-identifier checks
src/pdf_processor.py           PDF validation, native extraction, page rendering, and routing
src/ocr_service.py             Local-only Tesseract OCR adapter
src/text_normalizer.py         Conservative text cleanup and transformation provenance
src/workflow.py                Extraction, evidence validation, and QA orchestration
src/extractor.py               Shared literal-evidence and documentation support helpers
src/ml_model.py                TF-IDF + logistic regression, Linear SVM, and XGBoost models
src/evidence_validator.py      Exact substring and character-offset checks
src/qa_detector.py             Documentation issue detection and review priority
src/evaluation.py              Synthetic reference-set evaluation
src/display.py                 Safe report rendering and evidence highlighting
src/review_workflow.py         Review-state validation and append-only session audit events
src/exporter.py                Reviewed JSON/CSV serialization and spreadsheet safety
src/utils.py                   Synthetic fixture and gold-annotation loading
data/synthetic_reports.json    Synthetic demonstration reports
data/sample_gold_annotations.csv
models/                        Local trained joblib artifacts (retrainable)
scripts/validate_demo_data.py  Fixture and annotation integrity check
scripts/train_ml_model.py      Train/save all three local ML models
tests/                         Unit tests
outputs/                       Local generated artifacts; ignored by version control
```

UI, extraction logic, evidence validation, QA detection, review state, evaluation, and export are separated by module. Structured extraction output is validated before display; deterministic evidence validation is an additional gate rather than a substitute for human review.

### Three supervised models — demo/unvalidated

The three model paths in [`src/ml_model.py`](src/ml_model.py) are local supervised classifiers trained on the eight bundled synthetic reports:

| Method ID | Model | Artifact |
| --- | --- | --- |
| `ml` | TF-IDF + logistic regression | `models/pathology_ml_extractor.joblib` |
| `svm` | TF-IDF + Linear SVM | `models/pathology_svm_extractor.joblib` |
| `xgboost` | TF-IDF + XGBoost | `models/pathology_xgboost_extractor.joblib` |

Each model learns a separate classifier for each of the four fields from report text and gold annotations. Character n-gram TF-IDF supplies the input features. The `ml` identifier remains assigned to logistic regression for audit compatibility.

1. The selected classifier predicts a known field value or documentation-state label.
2. Literal-evidence helpers locate support for that prediction in the original report. They do not supply an alternative answer when a classifier prediction fails.
3. Unanchored predictions are withheld. Previously unseen measurements and labels may require manual review because these are closed-set classifiers, not sequence-labeling extractors.
4. Exact-evidence validation and documentation QA run for every model. They retain source offsets, flag conflicts or uncertainty, and refuse invented pT/pN categories.
5. Linear SVM decision margins are not calibrated probabilities. Model scores must not be interpreted as validated clinical confidence.

Train or refresh all three models from the bundled synthetic gold set:

```bash
python scripts/train_ml_model.py
```

To train one model, use `--method ml`, `--method svm`, or `--method xgboost`. A custom artifact destination requires a single selected model, for example:

```bash
python scripts/train_ml_model.py --method svm --output models/custom_svm.joblib
```

Application use never trains models automatically. Missing, incompatible, or outdated artifacts fail safely and direct the developer to retrain. The bundled evaluation uses the training fixtures and must remain labeled **Illustrative synthetic results**; it provides no estimate of generalization or clinical performance.

## Verification

Run the checks supported by this repository from its root:

```bash
python scripts/validate_demo_data.py
python -m pytest -q
python -m compileall -q app.py src scripts tests
```

Then start Streamlit and manually verify report entry, each of the three models, the three-model comparison, evidence navigation, documentation issues, review actions, audit history, and JSON/CSV downloads at desktop and mobile widths. Confirm the model details page labels every model as demo/unvalidated while it is trained only on synthetic examples. Do not report a command or visual check as passing unless it was actually run.

## Privacy and scope

- Use only the bundled synthetic fixtures or reports explicitly approved for the local research workflow.
- Do not commit or redistribute raw clinical text, direct identifiers, TCGA participant barcodes, local exports, or review notes.
- This prototype is not a HIPAA-compliant storage, access-control, or audit system. Review browser downloads and local output files before sharing them.
- NGS, radiology, prognosis, treatment recommendations, EHR integration, patient-facing use, and automated clinical staging are out of scope.

Local raw/processed data paths and generated outputs are ignored by [`.gitignore`](.gitignore). No real-world dataset is bundled as an active application feature.
The legacy `scripts/prepare_tcga_lung_reports.py` entry point now fails closed and cannot download, label, or load patient-derived reports. Only the three files named in [`data/README.md`](data/README.md) belong in a shared prototype package.

## Limitations and next milestone

- All three supervised models are trained on only eight synthetic reports and have no clinical validation.
- Closed-set classifiers cannot reliably return values absent from their training labels; evidence checks withhold unanchored guesses and manual correction remains necessary.
- Shared evidence-support checks remain sensitive to wording and section structure.
- Synthetic evaluation reuses training reports and must not be interpreted as independent model validation.
- The eight-report synthetic set has no independent annotator, adjudication, inter-rater reliability, or external validation.
- Review state and exports are prototype-grade and require further security and provenance work before use with approved non-synthetic text.
- No clinical performance, efficiency benefit, or safety claim has been established.

The recommended next milestone is a blinded evaluation on a larger, independently annotated, approved dataset with two-reviewer adjudication, strict provenance, prespecified metrics, and measured reviewer time—while preserving the same evidence and abstention gates.
