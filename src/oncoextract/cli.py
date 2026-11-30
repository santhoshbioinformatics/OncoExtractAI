"""Command-line interface for the local research pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from oncoextract.config import get_settings
from oncoextract.logging_config import configure_logging

if TYPE_CHECKING:
    from oncoextract.pipeline.preparation import PreparationStage
    from oncoextract.pipeline.study import StudyStage


app = typer.Typer(
    name="oncoextract",
    help="Prepare lung pathology review drafts and run approved human-label studies.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
logger = logging.getLogger(__name__)

LabelManifest = Annotated[
    Path | None,
    typer.Option(
        "--labels",
        help="Approved human review manifest. Defaults to ONCOEXTRACT_HUMAN_LABELS_MANIFEST.",
    ),
]


def _log_progress(stage: str, completed: int, total: int, state: str) -> None:
    logger.info(
        "pipeline_progress",
        extra={"stage": stage, "completed": completed, "total": total, "state": state},
    )


def _run_preparation(stage: PreparationStage) -> None:
    from oncoextract.pipeline.preparation import run_preparation

    configure_logging()
    try:
        result = run_preparation(get_settings(), stage, progress=partial(_log_progress, stage))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.error(
            "preparation_input_unavailable",
            extra={
                "stage": stage,
                "error_type": type(error).__name__,
                "hint": "Check the configured audit manifest, source PDFs, and working directories.",
            },
        )
        raise typer.Exit(1) from None
    typer.echo(json.dumps(asdict(result), sort_keys=True))
    if result.failed:
        if "model_unavailable" in result.failures:
            logger.error(
                "preparation_model_unavailable",
                extra={
                    "hint": "Configure ONCOEXTRACT_MODEL_DIR with a trusted logistic regression "
                    "artifact, or run python scripts/train_ml_model.py --method ml for the demo."
                },
            )
        raise typer.Exit(1)


def _run_study(stage: StudyStage, labels: Path | None) -> None:
    from oncoextract.pipeline.study import StudyError, run_study

    configure_logging()
    try:
        result = run_study(
            get_settings(), stage, manifest_path=labels, progress=partial(_log_progress, stage)
        )
    except StudyError as error:
        logger.error("study_rejected", extra={"stage": stage, "reason": str(error)})
        raise typer.Exit(1) from None
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.error(
            "study_input_unavailable",
            extra={
                "stage": stage,
                "error_type": type(error).__name__,
                "hint": "Check the configured approval manifest and study working directories.",
            },
        )
        raise typer.Exit(1) from None
    summary = asdict(result)
    summary["directory"] = str(result.directory)
    typer.echo(json.dumps(summary, sort_keys=True))


@app.command()
def ocr() -> None:
    """Extract page text from the configured audited PDF sources."""
    _run_preparation("ocr")


@app.command()
def extract() -> None:
    """Run evidence-checked machine extraction using the OCR stage."""
    _run_preparation("extract")


@app.command()
def draft() -> None:
    """Publish unverified drafts for review, including prerequisite stages."""
    _run_preparation("draft")


@app.command("index")
def index_queue() -> None:
    """Build attention metadata for installed drafts without changing them."""
    from oncoextract.review.queue import refresh_attention_index
    from oncoextract.review.service import ReviewService

    configure_logging()
    try:
        result = refresh_attention_index(ReviewService(get_settings()))
    except (OSError, RuntimeError, ValueError) as error:
        logger.error(
            "review_index_failed",
            extra={
                "error_type": type(error).__name__,
                "hint": "Check the configured draft folders and writable pipeline cache.",
            },
        )
        raise typer.Exit(1) from None
    typer.echo(json.dumps(asdict(result), sort_keys=True))
    if result.unreadable:
        raise typer.Exit(1)


@app.command()
def train(labels: LabelManifest = None) -> None:
    """Train the three model families on the approved training split."""
    _run_study("train", labels)


@app.command()
def compare(labels: LabelManifest = None) -> None:
    """Compare the three models on one held-out human review cohort."""
    _run_study("compare", labels)


@app.command()
def evaluate(labels: LabelManifest = None) -> None:
    """Generate the JSON, CSV, and Markdown model evaluation report."""
    _run_study("evaluate", labels)


@app.command()
def export(labels: LabelManifest = None) -> None:
    """Export an aggregate evaluation bundle and its study manifest."""
    _run_study("export", labels)
