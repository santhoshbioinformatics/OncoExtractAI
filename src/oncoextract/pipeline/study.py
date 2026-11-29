"""Reproducible training and evaluation from attested human review snapshots."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any, Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from oncoextract.config import Settings
from oncoextract.evaluation.study_metrics import (
    FieldScore,
    confusion_csv,
    evaluation_report,
    metrics_csv,
    score_predictions,
)
from oncoextract.extraction.workflow import ExtractionPipelineError, run_extraction_pipeline
from oncoextract.io.artifacts import write_text_once
from oncoextract.models.ml_model import MODEL_METHODS, MLModelError, PathologyMLExtractor
from oncoextract.review.dataset_review import ReviewState, validate_completion
from oncoextract.review.service import ReviewError, ReviewService
from oncoextract.schemas import CORE_VARIABLES, CancerType, CoreVariableName, ModelMethod

StudyStage = Literal["train", "compare", "evaluate", "export"]
Progress = Callable[[int, int, str], None]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_AI_REVIEWER = "sandy (ai-assisted)"
_PACKAGES = ("joblib", "numpy", "pydantic", "scikit-learn", "scipy", "xgboost")
_IMPLEMENTATION_FILES = (
    "evaluation/evaluation.py",
    "evaluation/study_metrics.py",
    "extraction/evidence_validator.py",
    "extraction/extractor.py",
    "extraction/qa_detector.py",
    "extraction/workflow.py",
    "models/ml_model.py",
    "pipeline/study.py",
    "review/dataset_review.py",
    "schemas.py",
)


class StudyError(ValueError):
    """A safe, actionable study error suitable for the CLI."""


class _StructuredDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Approval(_StructuredDocument):
    report_id: Identifier
    case_id: Identifier
    cohort: CancerType
    review_sha256: Digest
    human_attested: bool


class _Approvals(_StructuredDocument):
    schema_version: Literal[1]
    reviews: list[_Approval] = Field(min_length=1)


class _TrainingReceipt(_StructuredDocument):
    schema_version: Literal[1] = 1
    run_id: Digest
    method: ModelMethod
    artifact_sha256: Digest


class _ScoringReceipt(_StructuredDocument):
    schema_version: Literal[1] = 1
    run_id: Digest
    method: ModelMethod
    artifact_sha256: Digest
    fields: dict[CoreVariableName, FieldScore]


@dataclass(frozen=True)
class StudyResult:
    """Location and progress counts for the requested stage."""

    run_id: str
    directory: Path
    cache_hits: int
    completed: int
    train_reports: int
    test_reports: int


@dataclass(frozen=True)
class _ReviewedReport:
    approval: _Approval
    state: ReviewState
    text: str

    def model_input(self) -> dict[str, Any]:
        ranges: list[tuple[int, int, int]] = []
        start = 0
        for page_number, page in enumerate(self.state["pages"], start=1):
            end = start + len(page["text"])
            ranges.append((page_number, start, end))
            start = end + 2
        return {
            "report_id": self.approval.report_id,
            "cancer_type": self.approval.cohort,
            "text": self.text,
            "page_ranges": ranges,
        }


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_approvals(path: Path | None) -> _Approvals:
    if path is None:
        raise StudyError(
            "Provide a human review approval manifest using --labels or "
            "ONCOEXTRACT_HUMAN_LABELS_MANIFEST."
        )
    try:
        return _Approvals.model_validate_json(path.expanduser().read_bytes())
    except (OSError, ValidationError):
        raise StudyError(
            "The approval manifest could not be read or does not match schema version 1."
        ) from None


def _has_ai_attribution(state: ReviewState) -> bool:
    return any(
        item["reviewer"].strip().casefold() == _AI_REVIEWER
        for records in (state["history"], state["pages"])
        for item in records
    )


def _load_human_reports(approved: _Approvals, settings: Settings) -> list[_ReviewedReport]:
    service = ReviewService(settings)
    reports: list[_ReviewedReport] = []
    seen_reports: set[str] = set()
    seen_sources: set[str] = set()
    text_groups: dict[str, str] = {}
    for approval in sorted(approved.reviews, key=lambda row: row.report_id):
        if not approval.human_attested:
            raise StudyError("Every approved record requires affirmative human-only attestation.")
        if approval.report_id in seen_reports:
            raise StudyError("The approval manifest lists the same report more than once.")
        seen_reports.add(approval.report_id)
        try:
            snapshot = service.load(approval.report_id)
            legacy = service.load_legacy(approval.report_id) if snapshot is not None else None
        except ReviewError:
            raise StudyError("An approved review could not be loaded or is invalid.") from None
        if snapshot is None or snapshot.sha256 != approval.review_sha256:
            raise StudyError(
                "An approved review is missing or changed. Verify its current revision "
                "and update the approval manifest before continuing."
            )
        state = snapshot.state
        if _has_ai_attribution(state) or (legacy is not None and _has_ai_attribution(legacy.state)):
            raise StudyError("The approval manifest includes an AI-assisted or mixed review.")
        if legacy is not None and state["source_sha256"] != legacy.state["source_sha256"]:
            raise StudyError("An approved working review and its legacy source disagree.")
        if state["status"] != "reviewed" or not state["history"]:
            raise StudyError("Only completed reviews with recorded reviewer actions are eligible.")
        try:
            evidence = validate_completion(state)
        except ValueError:
            raise StudyError("An approved review does not pass completion validation.") from None
        if state.get("evidence") != evidence:
            raise StudyError("The stored evidence in an approved review could not be verified.")
        text = "\n\n".join(page["text"] for page in state["pages"])
        if (
            not text.strip()
            or state.get("is_synthetic") is True
            or approval.report_id.upper().startswith("SYN-")
            or text.lstrip().upper().startswith("SYNTHETIC DEMONSTRATION REPORT")
        ):
            raise StudyError("Approved reviews must contain nonempty, non-demo report text.")
        source_hash = state["source_sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", source_hash):
            raise StudyError("An approved review does not record a valid PDF source digest.")
        if source_hash in seen_sources:
            raise StudyError("Two approved reviews reference the same source PDF.")
        seen_sources.add(source_hash)
        text_group = text_groups.setdefault(_hash(text), approval.case_id)
        if text_group != approval.case_id:
            raise StudyError("The same verified text occurs in different case groups.")
        reports.append(_ReviewedReport(approval, state, text))
    return reports


def _split(
    reports: list[_ReviewedReport], seed: int, test_fraction: float
) -> tuple[list[_ReviewedReport], list[_ReviewedReport]]:
    cases = sorted({report.approval.case_id for report in reports})
    if len(cases) < 2:
        raise StudyError("The study needs reports from at least two separate case groups.")
    random.Random(seed).shuffle(cases)
    test_count = min(len(cases) - 1, math.ceil(len(cases) * test_fraction))
    held_out = set(cases[:test_count])
    train: list[_ReviewedReport] = []
    test: list[_ReviewedReport] = []
    for report in reports:
        (test if report.approval.case_id in held_out else train).append(report)
    if len(train) < 2:
        raise StudyError(
            "The split leaves fewer than two training reports. Approve more case groups "
            "or choose a smaller test fraction."
        )
    return train, test


def _run_manifest(
    train: list[_ReviewedReport], test: list[_ReviewedReport], settings: Settings
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    return {
        "schema_version": 1,
        "ground_truth": "human_attested",
        "seed": settings.seed,
        "test_fraction": settings.test_fraction,
        "methods": MODEL_METHODS,
        "python_version": list(sys.version_info[:3]),
        "dependencies": {package: version(package) for package in _PACKAGES},
        "implementation": {path: _checksum(root / path) for path in _IMPLEMENTATION_FILES},
        "reports": {
            partition: [
                {
                    "report_id_sha256": _hash(report.approval.report_id),
                    "case_id_sha256": _hash(report.approval.case_id),
                    "cohort": report.approval.cohort,
                    "review_sha256": report.approval.review_sha256,
                }
                for report in group
            ]
            for partition, group in (("train", train), ("test", test))
        },
    }


def _train(
    settings: Settings,
    directory: Path,
    run_id: str,
    train: list[_ReviewedReport],
    progress: Progress,
) -> tuple[dict[ModelMethod, _TrainingReceipt], int]:
    model_root = settings.assert_write_path(directory / "models", within=directory)
    model_root.mkdir(mode=0o700, exist_ok=True)
    inputs = [report.model_input() for report in train]
    labels = [
        {
            "report_id": report.approval.report_id,
            "variable_name": field,
            "documentation_status": report.state["annotations"][field]["status"],
            "gold_value": report.state["annotations"][field]["value"].strip() or None,
        }
        for report in train
        for field in CORE_VARIABLES
    ]
    receipts: dict[ModelMethod, _TrainingReceipt] = {}
    hits = 0
    for index, method in enumerate(MODEL_METHODS, start=1):
        target = settings.assert_write_path(model_root / method, within=model_root)
        if target.exists():
            try:
                receipt = _TrainingReceipt.model_validate_json(
                    (target / "receipt.json").read_bytes()
                )
                if (
                    receipt.run_id != run_id
                    or receipt.method != method
                    or receipt.artifact_sha256 != _checksum(target / "model.joblib")
                ):
                    raise ValueError
            except (OSError, ValueError):
                raise StudyError(
                    "A cached model failed its integrity check. Use a fresh pipeline cache directory."
                ) from None
            hits += 1
            progress(index, len(MODEL_METHODS), f"train/{method}: cached")
        else:
            progress(index - 1, len(MODEL_METHODS), f"train/{method}: training")
            with tempfile.TemporaryDirectory(prefix=".training-", dir=model_root) as scratch:
                working = Path(scratch)
                model = PathologyMLExtractor(method=method).train(inputs, labels, settings.seed)
                model.metadata.update(training_source="human_attested", study_run_id=run_id)
                artifact = model.save(working / "model.joblib")
                artifact.chmod(0o600)
                receipt = _TrainingReceipt(
                    run_id=run_id, method=method, artifact_sha256=_checksum(artifact)
                )
                write_text_once(working / "receipt.json", _json(receipt.model_dump(mode="json")))
                os.rename(working, target)
            progress(index, len(MODEL_METHODS), f"train/{method}: completed")
        receipts[method] = receipt
    return receipts, hits


def _compare(
    settings: Settings,
    directory: Path,
    run_id: str,
    test: list[_ReviewedReport],
    receipts: dict[ModelMethod, _TrainingReceipt],
    progress: Progress,
) -> tuple[dict[ModelMethod, dict[CoreVariableName, FieldScore]], int]:
    scores: dict[ModelMethod, dict[CoreVariableName, FieldScore]] = {}
    hits = 0
    for index, (method, trained) in enumerate(receipts.items(), start=1):
        checkpoint = settings.assert_write_path(
            directory / "comparison" / f"{method}.json", within=directory
        )
        if checkpoint.is_file():
            try:
                scored = _ScoringReceipt.model_validate_json(checkpoint.read_bytes())
                if (
                    scored.run_id != run_id
                    or scored.method != method
                    or scored.artifact_sha256 != trained.artifact_sha256
                    or set(scored.fields) != set(CORE_VARIABLES)
                    or any(score.reports != len(test) for score in scored.fields.values())
                ):
                    raise ValueError
            except (OSError, ValueError):
                raise StudyError(
                    "A cached comparison failed its integrity check. Use a fresh cache directory."
                ) from None
            hits += 1
            progress(index, len(MODEL_METHODS), f"compare/{method}: cached")
        else:
            progress(index - 1, len(MODEL_METHODS), f"compare/{method}: scoring")
            model = PathologyMLExtractor.load(
                directory / "models" / method / "model.joblib", method
            )
            fields = score_predictions(
                (
                    report.state,
                    run_extraction_pipeline(
                        report.model_input(),
                        method,
                        model=model,
                        model_version=f"{method}-sha256:{trained.artifact_sha256}",
                    ),
                )
                for report in test
            )
            scored = _ScoringReceipt(
                run_id=run_id, method=method, artifact_sha256=trained.artifact_sha256, fields=fields
            )
            write_text_once(checkpoint, _json(scored.model_dump(mode="json")))
            progress(index, len(MODEL_METHODS), f"compare/{method}: completed")
        scores[method] = scored.fields
    return scores, hits


def _publish(settings: Settings, directory: Path, files: dict[str, str]) -> int:
    paths = {
        settings.assert_write_path(directory / name, within=settings.evaluation_output_dir): content
        for name, content in files.items()
    }
    cached = all(path.is_file() for path in paths)
    for path, content in paths.items():
        try:
            write_text_once(path, content)
        except FileExistsError:
            raise StudyError(
                "An evaluation output conflicts. Use a fresh evaluation directory."
            ) from None
    return int(cached)


def run_study(
    settings: Settings,
    stage: StudyStage,
    *,
    manifest_path: Path | None = None,
    progress: Progress | None = None,
) -> StudyResult:
    """Run a human-only study stage, reusing immutable completed prerequisites."""
    notify: Progress = progress if progress is not None else lambda done, total, status: None
    approvals = _load_approvals(manifest_path or settings.human_labels_manifest)
    reports = _load_human_reports(approvals, settings)
    train, test = _split(reports, settings.seed, settings.test_fraction)
    try:
        manifest = _run_manifest(train, test, settings)
        run_id = _hash(_json(manifest))
        cache = settings.assert_write_path(
            settings.pipeline_cache_dir / "studies" / run_id, within=settings.pipeline_cache_dir
        )
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = settings.assert_write_path(cache / ".lock", within=cache)
        with FileLock(str(lock), timeout=60, mode=0o600):
            return _run_locked(settings, stage, cache, run_id, manifest, train, test, notify)
    except StudyError:
        raise
    except Timeout:
        raise StudyError("This study is busy. Retry when its current run has finished.") from None
    except PackageNotFoundError:
        raise StudyError("Study dependencies are missing. Run make setup and retry.") from None
    except (MLModelError, ExtractionPipelineError):
        raise StudyError(
            "Model training or scoring failed. Check the study inputs and setup."
        ) from None
    except (OSError, ValueError):
        raise StudyError(
            "The study could not be completed. Check its configured paths, inputs, and permissions."
        ) from None


def _run_locked(
    settings: Settings,
    stage: StudyStage,
    cache: Path,
    run_id: str,
    manifest: dict[str, Any],
    train: list[_ReviewedReport],
    test: list[_ReviewedReport],
    notify: Progress,
) -> StudyResult:
    receipts, hits = _train(settings, cache, run_id, train, notify)
    run_manifest = _json(
        {
            **manifest,
            "run_id": run_id,
            "model_artifacts": {
                method: receipt.artifact_sha256 for method, receipt in receipts.items()
            },
        }
    )
    write_text_once(
        settings.assert_write_path(cache / "run_manifest.json", within=cache), run_manifest
    )
    if stage == "train":
        return StudyResult(run_id, cache, hits, len(receipts), len(train), len(test))

    scores, hits = _compare(settings, cache, run_id, test, receipts, notify)
    if stage == "compare":
        return StudyResult(run_id, cache / "comparison", hits, len(scores), len(train), len(test))

    files = {
        "run_manifest.json": run_manifest,
        "metrics.json": _json(
            {
                "schema_version": 1,
                "run_id": run_id,
                "ground_truth": "human_attested",
                "train_reports": len(train),
                "test_reports": len(test),
                "models": {
                    method: {
                        field: {**score.metrics(), "status_confusion": score.status_confusion}
                        for field, score in fields.items()
                    }
                    for method, fields in scores.items()
                },
            }
        ),
        "metrics.csv": metrics_csv(scores),
        "confusion_matrix.csv": confusion_csv(scores),
        "report.md": evaluation_report(run_id, scores, len(train), len(test)),
    }
    evaluation = settings.evaluation_output_dir / run_id
    hits = _publish(settings, evaluation, files)
    notify(1, 1, "evaluate: cached" if hits else "evaluate: completed")
    if stage == "export":
        evaluation = settings.evaluation_output_dir / "exports" / run_id
        hits = _publish(settings, evaluation, files)
        notify(1, 1, "export: cached" if hits else "export: completed")
    return StudyResult(run_id, evaluation, hits, 1, len(train), len(test))
