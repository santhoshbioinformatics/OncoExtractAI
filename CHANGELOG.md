# Changelog

## Unreleased

### Vercel deployment

- Add a staging command that uploads only the public workspace assets to Vercel and routes API requests to the HTTPS Docker backend.

### 2026-12-01 · Workspace sign-in

- Open the product on a dedicated sign-in page. Sign-in and account creation open the workbench, and sign-out returns to sign-in.

### 2026-12-01 · Browser workbench and hosting

- Add a responsive company workbench with drag-and-drop reports, staged source verification, evidence highlighting, reviewed exports, benchmarks, and plan management.
- Serve the website and existing company services from a single ASGI app with session cookies, private in-memory drafts, version checks, and a signed Stripe test webhook endpoint.
- Add a portable product container, a sample-only hosting policy, and instructions for HTTPS with a free hostname.
- Remove two unused launcher aliases and a duplicate local skill link.

### 2026-12-01 · Local company extraction product

- Add an authenticated company workspace with three-model extraction, page verification, human answer review, and session-only document exports.
- Add transactional company quotas and Stripe test-mode checkout, customer portal, and signed subscription webhooks.
- Add configurable private account storage, trusted model manifests, local launch commands, and product setup instructions.
- Bound expanded Word archive size and member count before parsing uploads.

### 2026-12-01 · Conflict evidence validation

- Validate machine-predicted conflict candidates before pairing their evidence. Request manual review when fewer than two supported alternatives remain.
- Add synthetic regressions for repeated alternatives and inference through all three model families.

### 2026-11-29 · Phase 5 product documentation

- Add product quickstarts, an architecture diagram, and reproducible synthetic results to the README.
- Publish the reviewer guide, contribution instructions, and model and data card. Retain the MIT license.

### 2026-11-29 · Reviewer compatibility fix

- Keep review and adjudication usable on Streamlit 1.53.1 with native fallbacks for navigation, PDF labels, alerts, and the verified-text panel.

### 2026-11-29 · Phase 4 quality and container deployment

- Add targeted quality regressions, a legacy-schema check using temporary copies, and an 80% package coverage gate.
- Add locked lint, type, and test checks on GitHub Actions for pushes and pull requests.
- Add a non-root reviewer image and Compose setup with read-only input mounts and persistent review work storage.

### 2026-11-29 · Phase 3 review workspace

- Redesign the Streamlit workspace around a filterable queue, selected-report loading, and accessible page and field editors.
- Add autosave, saved-revision feedback, per-field completion guidance, keyboard shortcuts, and AI-assisted review banners.
- Support independent reviewer lanes, two-reviewer adjudication, and export of finalized labels.

### 2026-11-29 · Phase 2 pipeline and review backend

- Add a Typer CLI with resumable OCR, extraction, and draft stages and structured progress.
- Train and compare three models on a seeded case split from explicitly approved human reviews. Save per-field metrics, confusion matrices, and aggregate exports.
- Route persistent review access through a validating service with locked revision checks and atomic writes.

### 2026-11-29 · Phase 1 structure and hygiene

- Organize the apps and installable `oncoextract` package by responsibility. Keep the original Streamlit commands and source imports available.
- Centralize source paths and working directories in typed settings. Continue legacy review revisions in writable overlays and publish new batch and model artifacts in separate working directories.
- Pin runtime and development dependencies. Add Make targets, Ruff, mypy, and a pre-commit secret check. Use temporary synthetic models in app integration tests.
- Add structured CLI logs, retire one-off app rewrites, and require explicit opt-in for legacy GDC acquisition. Mark its heuristic outputs as draft suggestions.

### 2026-11-29 · Phase 0 audit

- Inventory the persistent review app, research demo, pipeline scripts, source modules, dependencies, tests, and data boundaries.
- Record the legacy review schema and completion rules, AI-assisted provenance findings, and the prioritized refactor.
- Document the decisions for protected data paths, human-only evaluation, and retaining Streamlit.
