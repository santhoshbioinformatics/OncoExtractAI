# Local configuration

Run the apps and scripts from the checkout root. Copy [`.env.example`](../.env.example) to `.env` to supply path overrides. Exported environment variables take precedence. Use absolute paths for shared configuration across working directories.

## Source and working paths

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `ONCOEXTRACT_WORKSPACE_ROOT` | Checkout root | Anchor for default source locations |
| `ONCOEXTRACT_PDF_ROOT` | `Final dataset/` | Primary PDF source, including legacy references beginning with `Final dataset/` |
| `ONCOEXTRACT_ALTERNATE_PDF_ROOT` | `OncoExtractAI_Data/` | Secondary PDF source |
| `ONCOEXTRACT_AUDIT_MANIFEST` | `outputs/dataset_audit/pdf_audit.json` | Existing batch preparation manifest |
| `ONCOEXTRACT_DRAFT_DIR` | `outputs/dataset_preparation/` | Existing machine drafts |
| `ONCOEXTRACT_LEGACY_REVIEW_DIR` | `outputs/human_reviews/` | Existing JSON reviews |
| `ONCOEXTRACT_MODEL_DIR` | `models/` | Trusted model artifacts read by the apps |
| `ONCOEXTRACT_DEMO_DATA_DIR` | `data/` | Synthetic reports, reference annotations, and blank template |
| `ONCOEXTRACT_WORK_ROOT` | `~/.local/share/oncoextract/` | Parent of new working directories |
| `ONCOEXTRACT_DRAFT_OUTPUT_DIR` | `<work root>/drafts/` | New prepared drafts and indexes |
| `ONCOEXTRACT_REVIEW_DIR` | `<work root>/reviews/` | Writable review snapshots |
| `ONCOEXTRACT_MODEL_OUTPUT_DIR` | `<work root>/models/` | Newly trained artifacts. Also searched when a model is absent from the configured model source. |
| `ONCOEXTRACT_DATASET_OUTPUT_DIR` | `<work root>/datasets/` | Output of explicit legacy GDC acquisition |

Use a private, locally resident working directory. To use a separate external copy of existing sources, point the input settings at that copy. Writers reject paths inside the protected input locations, including the legacy workspace directories. Relative PDF references from old manifests resolve against the matching configured source root. Absolute PDF references must resolve within a configured PDF root.

The review queue includes both existing and newly prepared drafts and prefers the existing draft if a report appears in both. The app loads the working review when present, then falls back to the source review. The first save to the working directory carries forward the revision and history from the source.

Batch preparation and training publish new artifacts in their respective working directories. Choose a fresh destination for a different batch or training run. To run the app with freshly generated weights, point the app's `ONCOEXTRACT_MODEL_DIR` at that run's output, or leave the configured source without an artifact of that model family. Load only trusted Joblib files.

## Processing options

`ONCOEXTRACT_TESSERACT_COMMAND` defaults to `tesseract` and also accepts an absolute executable path. `ONCOEXTRACT_SEED` defaults to `13` for the synthetic training CLI. Install Tesseract and the required language data with the operating system package manager.
