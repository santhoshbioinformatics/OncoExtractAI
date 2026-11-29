# Model and data card

## Intended use

OncoExtractAI-QA is a local research tool for creating and reviewing structured abstractions from lung pathology reports. The four fields are histologic diagnosis, tumor size, and explicitly documented pathological T and N categories. Reviewers verify the page transcription and the evidence for each answer. Diagnosis, treatment, autonomous staging, and use in clinical decisions are outside the intended scope.

## Data sources

| Source | Content and intended use |
| --- | --- |
| Bundled synthetic fixtures | Eight handcrafted, watermarked reports and 32 reference field annotations. The interactive demo trains and scores on these same reports. The fixtures exercise missing, negated, uncertain, conflicting, superseded, and supported documentation. |
| Local TCGA input | Lung adenocarcinoma (`TCGA-LUAD`) and lung squamous cell carcinoma (`TCGA-LUSC`) pathology report PDFs. The workspace may also contain derived OCR text, machine drafts, and saved reviews. A site's installed reports and their cohort distribution depend on the configured input collection. |
| Approved human study input | One completed review snapshot per report, with verified page text and four field annotations. The operator supplies a case identifier to group all reports from the same case. |

The public repository contains synthetic fixtures. Sites supply their own authorized report and review sources through local configuration. [Fixture inventory](../data/README.md) · [Input paths](../configs/README.md) · [NCI cohort definitions](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tcga-study-abbreviations)

## Preparation and models

The batch pipeline extracts native PDF text and applies local Tesseract OCR to pages flagged in the input audit. It creates machine drafts with text and proposed annotations. The reviewer opens a selected report alongside its source PDF so people can correct the transcription and confirm the four fields. Studies train and score on the reviewed page text. [Batch and study workflow](PIPELINE.md)

| Method ID | Estimator |
| --- | --- |
| `ml` | Logistic regression |
| `svm` | Linear support vector classifier |
| `xgboost` | XGBoost classifier |

Each family fits a separate closed-set classifier for each field using character 3- to 5-gram TF-IDF features from the report text. A field with a single observed training label uses a constant classifier. Shared evidence and documentation checks locate literal support for the predicted label, withhold unsupported values, and flag cases for review. Tumor measurements and node counts do not establish pathological T or N categories. [Model implementation](../src/oncoextract/models/ml_model.py) · [Extraction workflow](../src/oncoextract/extraction/workflow.py)

## Human label eligibility

Each study entry names the report, case and cohort, attests to human-only authorship, and records the SHA-256 of the exact review JSON. The study checks completion and evidence against the pinned snapshot. A changed revision requires new approval. A report with AI-assisted attribution in page verification or edit history is ineligible, including attribution inherited from an existing legacy review. This includes the reviewer identity `Sandy (AI-assisted)`. Draft suggestions, bundled demo reports, and duplicate source PDFs are ineligible. [Approval manifest guide](PIPELINE.md#approve-labels-for-a-model-study)

Two independent human reviews can be adjudicated in the reviewer. Each final snapshot records the source revisions and the adjudicator's field decisions. To use final snapshots in a study, approve their exact bytes individually. Reviewer names are entered in the local UI. The operator's attestation and provenance checks are part of label approval. [Adjudication workflow](REVIEWER_GUIDE.md#adjudicate-independent-reviews)

## Evaluation and evidence

All three models share a seeded train and test split. `ONCOEXTRACT_SEED` defaults to `13`, and `ONCOEXTRACT_TEST_FRACTION` defaults to `0.25`. The split shuffles case groups across both cohorts. All approved reports from a case stay in the same partition. The run manifest records settings, dependencies, code and artifact digests, and hashed identifiers for the split. [Study implementation](../src/oncoextract/pipeline/study.py)

| Reported quantity | Interpretation |
| --- | --- |
| Per-field precision, recall, and F1 | Retrieval of nonempty reviewed values on held-out cases. A wrong nonempty prediction counts as both a false positive and a false negative. Equivalent centimetre and millimetre measurements match by exact decimal magnitude. |
| Correct abstentions | Count of observations with an empty reviewed value and an empty prediction. |
| Per-field documentation-status accuracy and confusion matrix | Human-reviewed status is the row and predicted status is the column. These counts measure documentation status separately from value retrieval. |

Rates with zero denominators are recorded as missing. `evaluate` writes `metrics.json`, `metrics.csv`, `confusion_matrix.csv`, `report.md`, and `run_manifest.json`. `export` publishes an aggregate evaluation bundle. [Scoring implementation](../src/oncoextract/evaluation/study_metrics.py) · [Output locations](PIPELINE.md#train-compare-evaluate-and-export)

The published demo scores are **Illustrative synthetic results**. They are in-sample workflow checks across eight reports and 32 fields. Held-out human performance remains unreported. The Phase 0 audit found no eligible legacy labels for a human-only evaluation. [Demo results](../README.md#results) · [Phase 0 audit](AUDIT.md)

## Limitations

- Closed-set classifiers depend on the training vocabulary and may abstain on previously unseen diagnoses, measurements, or category labels.
- OCR errors, unusual report layouts, repeated phrases, uncertain statements, and complex amendments can reduce reliability and require manual review.
- Model outputs and SVM decision margins lack clinical calibration. The synthetic fixture count and design cannot establish clinical performance, subgroup reliability, or reviewer efficiency.
- A case-level split protects against reuse of reports from the same declared case. Generalization to different institutions, report templates, populations, or periods requires independent validation.

## Privacy and access

- Keep source PDFs, text, local drafts and reviews, approval manifests, model artifacts, and exports in private storage. Review evidence and notes can reproduce source text. Run the app on a trusted local machine or within approved access controls.
- Treat study manifests and aggregate outputs as private. Hashes aid run verification, and small counts can still reveal information about a cohort. Load Joblib artifacts only from trusted sources.
- The MIT license covers the software. Handle TCGA data under the applicable source terms, institutional approvals, and any relevant data use agreement. GDC policy prohibits attempts to reidentify participants. [Software license](../LICENSE.md) · [NCI GDC data analysis policies](https://gdc.cancer.gov/analyze-data/data-analysis-policies)
