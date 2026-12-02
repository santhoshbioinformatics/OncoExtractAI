"""Load configured model snapshots and meter company extraction runs."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from oncoextract.config import Settings
from oncoextract.extraction.workflow import artifact_version, run_extraction_pipeline
from oncoextract.io.report_input import ReportInputError, prepare_report, sanitize_report_text
from oncoextract.models.ml_model import MODEL_METHODS, PathologyMLExtractor
from oncoextract.ocr.pdf_processor import assemble_accepted_text
from oncoextract.product.accounts import ProductError, ProductStore
from oncoextract.schemas import CORE_VARIABLES, ExtractionResult, ModelMethod, ProcessedDocument

_LABELS = {"ml": "Logistic regression", "svm": "Linear SVM", "xgboost": "XGBoost"}
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_EVALUATION_BYTES = 1024 * 1024


class _ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    label: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("path")
    @classmethod
    def absolute_artifact(cls, path: Path) -> Path:
        if not path.is_absolute() or path.suffix != ".joblib":
            raise ValueError("A model requires an absolute Joblib path.")
        return path.resolve()


class _ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    models: dict[ModelMethod, _ModelEntry]
    evaluation_path: Path | None = None

    @model_validator(mode="after")
    def complete_families(self) -> _ModelManifest:
        if set(self.models) != set(MODEL_METHODS):
            raise ValueError("Configure all three model families.")
        if self.evaluation_path is not None:
            if not self.evaluation_path.is_absolute():
                raise ValueError("An evaluation requires an absolute path.")
            self.evaluation_path = self.evaluation_path.resolve()
        return self


def _bounded_bytes(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("The configured metadata file is too large.")
    return raw


@lru_cache(maxsize=3)
def _verified_model(
    path: str, modified_ns: int, size: int, expected_sha256: str
) -> tuple[PathologyMLExtractor, str]:
    """Deserialize the same immutable bytes whose digest was verified."""
    source = Path(path)
    try:
        before = source.stat()
        if (before.st_mtime_ns, before.st_size) != (modified_ns, size):
            raise ValueError("The artifact changed before loading.")
        raw = source.read_bytes()
        after = source.stat()
        if (after.st_mtime_ns, after.st_size) != (modified_ns, size):
            raise ValueError("The artifact changed during loading.")
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("The artifact digest does not match its configuration.")
        # Joblib can execute code. Only an operator-configured, pinned artifact
        # reaches this point; report uploads can never become model paths.
        with tempfile.TemporaryDirectory(prefix="oncoextract-model-") as temporary:
            snapshot = Path(temporary) / "model.joblib"
            snapshot.write_bytes(raw)
            snapshot.chmod(0o600)
            model = PathologyMLExtractor.load(snapshot)
            fingerprint = artifact_version(snapshot, cast(ModelMethod, model.method))
        return model, fingerprint
    except Exception:
        raise ProductError(
            "The configured model could not be verified. Ask the operator to check its manifest."
        ) from None


def _rate(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    number = float(cast(int | float, value))
    return number if math.isfinite(number) and 0 <= number <= 1 else None


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class ProductRuntime:
    """Enforce account quotas around explicit, evidence-checked model inference."""

    def __init__(self, settings: Settings, store: ProductStore) -> None:
        self.settings = settings
        self.store = store

    def _manifest(self) -> _ModelManifest:
        path = self.settings.product_model_manifest
        if path is None:
            raise ProductError("The operator needs to configure the model manifest.")
        try:
            return _ModelManifest.model_validate_json(_bounded_bytes(path, _MAX_MANIFEST_BYTES))
        except (OSError, ValueError, ValidationError):
            raise ProductError("The configured model manifest is unavailable or invalid.") from None

    def model_catalog(self) -> list[dict[str, Any]]:
        """List configured model files without loading weights or report data."""
        try:
            manifest = self._manifest()
        except ProductError as error:
            return [
                {
                    "method": method,
                    "label": _LABELS[method],
                    "available": False,
                    "training_source": None,
                    "error": str(error),
                }
                for method in MODEL_METHODS
            ]
        rows = []
        for method in MODEL_METHODS:
            entry = manifest.models[method]
            try:
                available = entry.path.is_file() and entry.path.stat().st_size > 0
            except OSError:
                available = False
            rows.append(
                {
                    "method": method,
                    "label": entry.label or _LABELS[method],
                    "available": available,
                    "training_source": None,
                    "integrity": "verified when extraction starts",
                    "error": None if available else "The configured model file is unavailable.",
                }
            )
        return rows

    def evaluation_summary(self) -> dict[str, Any] | None:
        """Return only approved aggregate keys from the configured evaluation file."""
        try:
            path = self._manifest().evaluation_path
            if path is None:
                return None
            data = json.loads(_bounded_bytes(path, _MAX_EVALUATION_BYTES))
            if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
                return None
            models = {}
            for method in MODEL_METHODS:
                fields = data["models"][method]
                models[method] = {
                    field: {
                        key: _rate(fields[field].get(key))
                        for key in ("precision", "recall", "f1_score")
                    }
                    for field in CORE_VARIABLES
                }
            source = data.get("training_source")
            return {
                "training_source": source
                if source
                in {"machine_drafts_exploratory", "human_attested", "bundled synthetic reports"}
                else "unspecified",
                "training_reports": _count(data.get("training_reports")),
                "test_reports": _count(data.get("test_reports")),
                "models": models,
            }
        except (ProductError, OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def extract(
        self,
        token: str,
        report: dict[str, Any],
        method: str,
        operation_id: str,
    ) -> ExtractionResult:
        """Charge one successful run and refund an extraction that cannot complete."""
        self.store.account(token)
        if method not in MODEL_METHODS:
            raise ProductError("Choose one of the three configured extraction models.")
        if not isinstance(report, dict):
            raise ProductError("Prepare a report before running extraction.")
        try:
            source = report.get("source", "pasted")
            validated = prepare_report(
                report.get("text", ""),
                source=source,
                approved=report.get("approved_for_local_use") is True,
                report_id=report.get("report_id"),
                cancer_type=report.get("cancer_type"),
            )
            if validated["text"] != report.get("text"):
                raise ReportInputError("Prepare the report text before running extraction.")
            if report.get("processed_document") is not None:
                document = ProcessedDocument.model_validate(report["processed_document"])
                accepted_text, _ = assemble_accepted_text(document)
                if sanitize_report_text(accepted_text) != validated["text"]:
                    raise ReportInputError(
                        "The report differs from its verified PDF transcription."
                    )
        except (ReportInputError, TypeError, ValueError):
            raise ProductError(
                "Prepare an approved report with valid text before running extraction."
            ) from None
        self.store.reserve_extraction(token, method, operation_id)
        try:
            entry = self._manifest().models[cast(ModelMethod, method)]
            stamp = entry.path.stat()
            model, fingerprint = _verified_model(
                str(entry.path), stamp.st_mtime_ns, stamp.st_size, entry.sha256
            )
            if model.method != method:
                raise ProductError("The configured model does not match the selected family.")
            result = run_extraction_pipeline(
                report,
                cast(ModelMethod, method),
                model=model,
                model_version=fingerprint,
            )
        except Exception:
            try:
                self.store.finish_extraction(token, operation_id, success=False)
            except ProductError:
                raise ProductError(
                    "Extraction stopped. Check the run status in Usage before retrying."
                ) from None
            raise ProductError(
                "Extraction could not complete. Its reserved credit has been released."
            ) from None
        self.store.finish_extraction(token, operation_id, success=True)
        return result
