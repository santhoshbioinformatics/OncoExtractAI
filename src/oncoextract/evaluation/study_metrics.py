"""Aggregate held-out predictions without exporting report text or field values."""

import csv
import io
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from oncoextract.evaluation.evaluation import values_match
from oncoextract.models.ml_model import MODEL_LABELS, MODEL_METHODS
from oncoextract.review.dataset_review import ReviewState
from oncoextract.schemas import (
    CORE_VARIABLES,
    CoreVariableName,
    DocumentationStatus,
    ExtractionResult,
    ModelMethod,
)


class FieldScore(BaseModel):
    """Value-retrieval counts and documentation-status observations for one field."""

    model_config = ConfigDict(extra="forbid", strict=True)

    true_positives: NonNegativeInt = 0
    false_positives: NonNegativeInt = 0
    false_negatives: NonNegativeInt = 0
    correct_abstentions: NonNegativeInt = 0
    status_confusion: dict[DocumentationStatus, dict[DocumentationStatus, NonNegativeInt]] = Field(
        default_factory=dict
    )

    def observe(
        self,
        expected: str | None,
        predicted: str | None,
        expected_status: DocumentationStatus,
        predicted_status: DocumentationStatus,
    ) -> None:
        """Count retrieval outcomes and record one documentation-status observation."""
        row = self.status_confusion.setdefault(expected_status, {})
        row[predicted_status] = row.get(predicted_status, 0) + 1
        if expected is None and predicted is None:
            self.correct_abstentions += 1
        elif expected is not None and predicted is not None and values_match(predicted, expected):
            self.true_positives += 1
        else:
            self.false_positives += predicted is not None
            self.false_negatives += expected is not None

    @property
    def reports(self) -> int:
        """Count evaluated reports for this field."""
        return sum(sum(row.values()) for row in self.status_confusion.values())

    def metrics(self) -> dict[str, int | float | None]:
        """Return denominator-aware rates and the counts from which they were derived."""
        tp, fp, fn = self.true_positives, self.false_positives, self.false_negatives
        status_correct = sum(row.get(status, 0) for status, row in self.status_confusion.items())
        return {
            "precision": _rate(tp, tp + fp),
            "recall": _rate(tp, tp + fn),
            "f1_score": _rate(2 * tp, 2 * tp + fp + fn),
            "status_accuracy": _rate(status_correct, self.reports),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "correct_abstentions": self.correct_abstentions,
            "reports": self.reports,
        }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_predictions(
    reports: Iterable[tuple[ReviewState, ExtractionResult]],
) -> dict[CoreVariableName, FieldScore]:
    """Compare each model result with one validated, completed human review."""
    scores = {field: FieldScore() for field in CORE_VARIABLES}
    for review, result in reports:
        for prediction in result.variables:
            gold = review["annotations"][prediction.variable_name]
            scores[prediction.variable_name].observe(
                gold["value"].strip() or None,
                prediction.extracted_value,
                DocumentationStatus(gold["status"]),
                prediction.documentation_status,
            )
    return scores


def _csv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def metrics_csv(scores: dict[ModelMethod, dict[CoreVariableName, FieldScore]]) -> str:
    """Serialize field retrieval rates for all three model families."""
    return _csv(
        [
            {"model": method, "field": field, **scores[method][field].metrics()}
            for method in MODEL_METHODS
            for field in CORE_VARIABLES
        ]
    )


def confusion_csv(scores: dict[ModelMethod, dict[CoreVariableName, FieldScore]]) -> str:
    """Serialize status-matrix cells, with human status in the actual column."""
    return _csv(
        [
            {
                "model": method,
                "field": field,
                "actual": actual.value,
                "predicted": predicted.value,
                "count": scores[method][field].status_confusion.get(actual, {}).get(predicted, 0),
            }
            for method in MODEL_METHODS
            for field in CORE_VARIABLES
            for actual in DocumentationStatus
            for predicted in DocumentationStatus
        ]
    )


def evaluation_report(
    run_id: str,
    scores: dict[ModelMethod, dict[CoreVariableName, FieldScore]],
    train_reports: int,
    test_reports: int,
) -> str:
    """Render value retrieval metrics and observed documentation-status matrices."""
    lines = [
        "# Human-reviewed model comparison",
        "",
        f"Study `{run_id}`",
        "",
        f"Training used {train_reports} reviewed reports. Evaluation used {test_reports} reports "
        "from separate cases.",
        "",
        "Precision, recall, and F1 measure the retrieval of nonempty reviewed values. Size "
        "comparisons use exact numeric equivalence across centimetres and millimetres. "
        "An incorrect nonempty value counts as both a false positive and a false negative. "
        "A dash indicates a zero denominator.",
        "",
        "| Model | Field | Precision | Recall | F1 | Status accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for method in MODEL_METHODS:
        for field in CORE_VARIABLES:
            metrics = scores[method][field].metrics()
            rates = [metrics[key] for key in ("precision", "recall", "f1_score", "status_accuracy")]
            cells = " | ".join("—" if rate is None else f"{rate:.3f}" for rate in rates)
            lines.append(f"| {MODEL_LABELS[method]} | {field.replace('_', ' ')} | {cells} |")

    lines.extend(
        [
            "",
            "## Documentation-status confusion matrices",
            "",
            "Rows are human-reviewed statuses. Columns are predicted statuses. Zero-only rows "
            "and columns are omitted here and retained in the CSV.",
        ]
    )
    for method in MODEL_METHODS:
        lines.extend(["", f"### {MODEL_LABELS[method]}"])
        for field in CORE_VARIABLES:
            matrix = scores[method][field].status_confusion
            columns = sorted({status for row in matrix.values() for status in row})
            lines.extend(
                [
                    "",
                    f"#### {field.replace('_', ' ').capitalize()}",
                    "",
                    "| Actual | " + " | ".join(status.value for status in columns) + " |",
                    "| --- | " + " | ".join("---:" for _ in columns) + " |",
                ]
            )
            for actual, row in sorted(matrix.items()):
                lines.append(
                    f"| {actual.value} | "
                    + " | ".join(str(row.get(status, 0)) for status in columns)
                    + " |"
                )
    return "\n".join(lines) + "\n"
