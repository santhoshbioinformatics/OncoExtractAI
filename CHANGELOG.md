# Changelog

## Unreleased

### 2026-11-29 · Phase 1 structure and hygiene

- Organize the apps and installable `oncoextract` package by responsibility. Keep the original Streamlit commands and source imports available.
- Centralize source paths and working directories in typed settings. Continue legacy review revisions in writable overlays and publish new batch and model artifacts in separate working directories.
- Pin runtime and development dependencies. Add Make targets, Ruff, mypy, and a pre-commit secret check. Use temporary synthetic models in app integration tests.
- Add structured CLI logs, retire one-off app rewrites, and require explicit opt-in for legacy GDC acquisition. Mark its heuristic outputs as draft suggestions.

### 2026-11-29 · Phase 0 audit

- Inventory the persistent review app, research demo, pipeline scripts, source modules, dependencies, tests, and data boundaries.
- Record the legacy review schema and completion rules, AI-assisted provenance findings, and the prioritized refactor.
- Document the decisions for protected data paths, human-only evaluation, and retaining Streamlit.
