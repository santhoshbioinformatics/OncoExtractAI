"""Three supervised TF-IDF classifiers with shared evidence validation.

Classifiers predict field values and documentation states. Evidence helpers may
validate or withhold a prediction; they never supply a replacement field value.
The bundled synthetic training cohort is a demonstration, not clinical validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from oncoextract.config import Settings, get_settings
from oncoextract.extraction.extractor import (
    PATTERNS,
    _choose_best_match,
    _conflict_key,
    _distinct_match_groups,
    _documented_no_value,
    _find_all_matches,
    _has_uncertainty,
    _issue_priority,
    _local_context,
    _make_evidence,
    _negation_evidence,
    _normalize_value,
    _resolve_current_matches,
)
from oncoextract.schemas import (
    CORE_VARIABLES,
    CoreVariableName,
    DocumentationStatus,
    EvidenceSpan,
    ExtractionResult,
    ModelMethod,
    QAIssue,
    QAIssueType,
    VariableExtraction,
    evidence_text_supports_status,
    evidence_text_supports_value,
    local_evidence_context,
)
from oncoextract.utils import get_iso_timestamp, load_gold_annotations, load_synthetic_reports

ABSENT_LABEL = "__ABSENT__"
CANNOT_ASSIGN_LABEL = "__CANNOT_ASSIGN__"
CONFLICT_LABEL = "__CONFLICT__"
NEGATED_LABEL = "__NEGATED__"
UNCERTAIN_PREFIX = "__UNCERTAIN__::"

MODEL_METHODS: tuple[ModelMethod, ...] = ("ml", "svm", "xgboost")
MODEL_LABELS = {
    "ml": "TF-IDF + Logistic Regression",
    "svm": "TF-IDF + Linear SVM",
    "xgboost": "TF-IDF + XGBoost",
}
MODEL_FORMAT_VERSION = 3
MIN_CONFIDENCE = 0.08
MIN_MARGIN = 0.01


class MLModelError(RuntimeError):
    """Raised when a model cannot be trained, loaded, or applied safely."""


def model_path_for_method(method: str, *, settings: Settings | None = None) -> Path:
    """Find a model in the configured source or local working directory."""
    if method not in MODEL_METHODS:
        raise MLModelError(f"Unsupported ML method: {method}.")
    settings = settings or get_settings()
    name = f"pathology_{method}_extractor.joblib"
    source = settings.model_dir / name
    return source if source.is_file() else settings.model_output_dir / name


@dataclass(frozen=True)
class FieldPrediction:
    """A model's label and score representation for a single field."""

    variable_name: CoreVariableName
    label: str
    confidence: float
    probabilities: dict[str, float]
    score_kind: str = "probability"
    decision_scores: dict[str, float] | None = None


def _require_sklearn() -> None:
    try:
        import joblib  # noqa: F401
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
        from sklearn.pipeline import Pipeline  # noqa: F401
    except ImportError as error:
        raise MLModelError(
            "scikit-learn and joblib are required. Install the project dependencies "
            "with: python -m pip install -r requirements.txt"
        ) from error


def _require_xgboost():
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as error:
        raise MLModelError(
            "XGBoost could not be loaded. Install the project dependencies with: "
            "python -m pip install -r requirements.txt. Check its native library "
            "requirements if installation succeeds but importing still fails."
        ) from error
    return XGBClassifier


def _status_label(status: DocumentationStatus, gold_value: str | None) -> str:
    value = (gold_value or "").strip()
    if status == DocumentationStatus.CONFLICTING:
        return CONFLICT_LABEL
    if status == DocumentationStatus.NEGATED:
        return NEGATED_LABEL
    if status == DocumentationStatus.NOT_DOCUMENTED and not value:
        return ABSENT_LABEL
    if status == DocumentationStatus.CANNOT_BE_ASSIGNED and value.casefold() not in {"ptx", "pnx"}:
        return CANNOT_ASSIGN_LABEL
    if status == DocumentationStatus.UNCERTAIN:
        return f"{UNCERTAIN_PREFIX}{value}"
    return value or ABSENT_LABEL


def _decode_label(label: str) -> tuple[str | None, DocumentationStatus | None]:
    special = {
        ABSENT_LABEL: DocumentationStatus.NOT_DOCUMENTED,
        CANNOT_ASSIGN_LABEL: DocumentationStatus.CANNOT_BE_ASSIGNED,
        CONFLICT_LABEL: DocumentationStatus.CONFLICTING,
        NEGATED_LABEL: DocumentationStatus.NEGATED,
    }
    if label in special:
        return None, special[label]
    if label.startswith(UNCERTAIN_PREFIX):
        return label[len(UNCERTAIN_PREFIX) :] or None, DocumentationStatus.UNCERTAIN
    return label, None


def _build_training_rows(
    reports: list[dict[str, Any]] | None = None,
    gold_rows: list[dict[str, Any]] | None = None,
) -> dict[str, list[tuple[str, str]]]:
    reports = reports if reports is not None else load_synthetic_reports()
    gold_rows = gold_rows if gold_rows is not None else load_gold_annotations()
    texts = {
        str(report["report_id"]): str(report["text"])
        for report in reports
        if isinstance(report.get("report_id"), str) and isinstance(report.get("text"), str)
    }
    by_variable: dict[str, list[tuple[str, str]]] = {name: [] for name in CORE_VARIABLES}
    seen: set[tuple[str, str]] = set()
    for row in gold_rows:
        report_id = str(row.get("report_id", ""))
        variable_name = str(row.get("variable_name", ""))
        if report_id not in texts or variable_name not in by_variable:
            continue
        key = (report_id, variable_name)
        if key in seen:
            raise MLModelError(f"Duplicate training annotation: {report_id}/{variable_name}.")
        seen.add(key)
        status = DocumentationStatus(str(row.get("documentation_status", "not_documented")))
        gold_value = row.get("gold_value")
        gold_value = str(gold_value).strip() if gold_value not in (None, "") else None
        by_variable[variable_name].append((texts[report_id], _status_label(status, gold_value)))
    for variable_name, rows in by_variable.items():
        if len(rows) < 2:
            raise MLModelError(
                f"Not enough labeled examples to train ML model for {variable_name}."
            )
    return by_variable


def _make_pipeline(seed: int = 13, method: str = "ml", single_class: bool = False):
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    model_path_for_method(method)
    if single_class:
        classifier = DummyClassifier(strategy="most_frequent")
    elif method == "ml":
        classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )
    elif method == "svm":
        classifier = LinearSVC(class_weight="balanced", random_state=seed, max_iter=5000)
    else:
        classifier = _require_xgboost()(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.1,
            min_child_weight=0,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ]
    )


class PathologyMLExtractor:
    """Four field classifiers belonging to one explicitly selected model family."""

    def __init__(
        self,
        method: str = "ml",
        pipelines: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        model_path_for_method(method)
        self.method = method
        self.pipelines = pipelines or {}
        self.metadata = metadata or {
            "format_version": MODEL_FORMAT_VERSION,
            "method": method,
            "model_name": f"pathology_tfidf_{method}_v{MODEL_FORMAT_VERSION}",
            "framework": "scikit-learn + xgboost" if method == "xgboost" else "scikit-learn",
            "variables": list(CORE_VARIABLES),
        }

    @property
    def is_ready(self) -> bool:
        """Return whether the extractor has a classifier for each core field."""
        return all(name in self.pipelines for name in CORE_VARIABLES)

    def train(
        self,
        reports: list[dict[str, Any]] | None = None,
        gold_rows: list[dict[str, Any]] | None = None,
        seed: int = 13,
    ) -> "PathologyMLExtractor":
        """Fit a classifier per core field using supplied or bundled labels."""
        _require_sklearn()
        if self.method == "xgboost":
            _require_xgboost()
        training = _build_training_rows(reports=reports, gold_rows=gold_rows)
        pipelines: dict[str, Any] = {}
        label_counts: dict[str, dict[str, int]] = {}
        class_labels: dict[str, list[str]] = {}
        constant_fields: list[str] = []
        for variable_name, rows in training.items():
            texts = [text for text, _ in rows]
            labels = [label for _, label in rows]
            classes = sorted(set(labels))
            class_labels[variable_name] = classes
            if len(classes) == 1:
                constant_fields.append(variable_name)
            # XGBClassifier requires contiguous integer classes; retain their
            # original field labels in the artifact for exact decoding.
            encoding = {label: index for index, label in enumerate(classes)}
            targets = [encoding[label] for label in labels] if self.method == "xgboost" else labels
            pipeline = _make_pipeline(seed=seed, method=self.method, single_class=len(classes) == 1)
            pipeline.fit(texts, targets)
            pipelines[variable_name] = pipeline
            label_counts[variable_name] = {label: labels.count(label) for label in classes}
        self.pipelines = pipelines
        self.metadata = {
            **self.metadata,
            "trained": True,
            "n_reports": len(
                {
                    report["report_id"]
                    for report in (reports if reports is not None else load_synthetic_reports())
                }
            ),
            "label_counts": label_counts,
            "class_labels": class_labels,
            "constant_fields": constant_fields,
            "min_confidence": MIN_CONFIDENCE,
            "score_kind": "decision_margin" if self.method == "svm" else "probability",
            "seed": seed,
            "training_source": "bundled synthetic reports"
            if reports is None
            else "provided labeled reports",
        }
        return self

    def save(self, path: str | Path | None = None) -> Path:
        """Serialize a trained extractor away from the protected artifact roots."""
        _require_sklearn()
        import joblib

        if not self.is_ready:
            raise MLModelError("Cannot save an untrained ML extractor.")
        settings = get_settings()
        if path is None:
            target = settings.assert_write_path(
                settings.model_output_dir / f"pathology_{self.method}_extractor.joblib",
                within=settings.model_output_dir,
            )
        else:
            target = settings.assert_unprotected(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipelines": self.pipelines, "metadata": self.metadata}, target)
        return target

    @classmethod
    def load(
        cls, path: str | Path | None = None, method: str | None = None
    ) -> "PathologyMLExtractor":
        """Load a trusted joblib artifact and check its format and field coverage."""
        _require_sklearn()
        import joblib

        target = Path(path) if path is not None else model_path_for_method(method or "ml")
        if not target.exists():
            raise MLModelError(
                f"ML model file not found at {target}. Train it with: python scripts/train_ml_model.py"
            )
        try:
            payload = joblib.load(target)
        except (ImportError, OSError, ValueError, TypeError, EOFError) as error:
            raise MLModelError(
                f"Could not load ML artifact {target}. Rebuild it with: python scripts/train_ml_model.py"
            ) from error
        if not isinstance(payload, dict):
            raise MLModelError(
                "Malformed ML artifact. Rebuild with: python scripts/train_ml_model.py"
            )
        pipelines = payload.get("pipelines")
        metadata = payload.get("metadata") or {}
        artifact_method = metadata.get("method") if isinstance(metadata, dict) else None
        if not isinstance(metadata, dict) or metadata.get("format_version") != MODEL_FORMAT_VERSION:
            raise MLModelError(
                "This ML artifact uses the retired hybrid format. Rebuild with: python scripts/train_ml_model.py"
            )
        if artifact_method not in MODEL_METHODS or (
            method is not None and artifact_method != method
        ):
            raise MLModelError(
                f"ML artifact method mismatch: requested {method}, found {artifact_method}."
            )
        if not isinstance(pipelines, dict) or set(pipelines) != set(CORE_VARIABLES):
            raise MLModelError("ML artifact is missing one or more variable pipelines.")
        classes = metadata.get("class_labels", {})
        if not isinstance(classes, dict) or any(not classes.get(name) for name in CORE_VARIABLES):
            raise MLModelError("ML artifact is missing its field label mappings.")
        return cls(method=artifact_method, pipelines=pipelines, metadata=metadata)

    def predict_fields(self, report_text: str) -> list[FieldPrediction]:
        """Predict one label and its associated scores for each core field."""
        if not self.is_ready:
            raise MLModelError("ML extractor is not trained or loaded.")
        if not isinstance(report_text, str) or not report_text.strip():
            raise MLModelError("Report text must be a non-empty string.")
        predictions: list[FieldPrediction] = []
        for variable_name in CORE_VARIABLES:
            pipeline = self.pipelines[variable_name]
            raw_classes = list(pipeline.classes_)
            classes = (
                [self.metadata["class_labels"][variable_name][int(label)] for label in raw_classes]
                if self.method == "xgboost"
                else [str(label) for label in raw_classes]
            )
            if len(classes) == 1:
                predictions.append(
                    FieldPrediction(
                        variable_name,
                        classes[0],
                        1.0,
                        {},
                        score_kind="constant",
                    )
                )
            elif self.method == "svm":
                margins = pipeline.decision_function([report_text])[0]
                if len(classes) == 2:
                    scores = [-float(margins), float(margins)]
                else:
                    scores = [float(score) for score in margins]
                best_index = max(range(len(scores)), key=scores.__getitem__)
                predictions.append(
                    FieldPrediction(
                        variable_name,
                        classes[best_index],
                        scores[best_index],
                        {},
                        score_kind="decision_margin",
                        decision_scores=dict(zip(classes, scores)),
                    )
                )
            else:
                proba = pipeline.predict_proba([report_text])[0]
                best_index = int(proba.argmax())
                predictions.append(
                    FieldPrediction(
                        variable_name,
                        classes[best_index],
                        float(proba[best_index]),
                        dict(zip(classes, (float(score) for score in proba))),
                    )
                )
        return predictions


def _anchor_value(
    variable_name: str,
    value: str,
    report_text: str,
) -> tuple[str | None, EvidenceSpan | None, list[str]]:
    """Locate an exact evidence span for a predicted value without inventing text."""

    normalized = _normalize_value(variable_name, value)
    all_matches = _find_all_matches(report_text, PATTERNS[variable_name])
    active_matches, _ = _resolve_current_matches(report_text, all_matches)
    matching = [
        match
        for match in active_matches
        if _normalize_value(variable_name, match[1]).casefold() == normalized.casefold()
    ]
    if not matching and not all_matches:
        # Fall back to a direct lexical search for the predicted value.
        # Never recover a known superseded mention, or match a valid category
        # as a prefix of an invalid one (for example, pN0 inside pN0a).
        pattern = re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)", re.IGNORECASE)
        direct = [
            (match.group(0), match.group(0), match.start(), match.end())
            for match in pattern.finditer(report_text)
        ]
        matching = direct
    if not matching:
        return None, None, []
    best = _choose_best_match(matching, variable_name) or matching[0]
    evidence = _make_evidence(report_text, best[2], best[3])
    alternatives = sorted(
        {
            _normalize_value(variable_name, match[1])
            for match in active_matches
            if _conflict_key(variable_name, match[1]) != _conflict_key(variable_name, normalized)
        }
    )
    return normalized, evidence, alternatives


def _prediction_is_decisive(prediction: FieldPrediction) -> bool:
    """Return True when the top label is sufficiently preferred over alternatives."""

    if prediction.score_kind == "constant":
        return True
    if prediction.score_kind == "decision_margin":
        ranked = sorted((prediction.decision_scores or {}).values(), reverse=True)
        return len(ranked) >= 2 and ranked[0] - ranked[1] >= MIN_MARGIN
    if prediction.confidence < MIN_CONFIDENCE:
        return False
    ranked = sorted(prediction.probabilities.values(), reverse=True)
    if len(ranked) >= 2 and (ranked[0] - ranked[1]) < MIN_MARGIN:
        return False
    return True


def _manual_review_variable(
    variable_name: CoreVariableName,
    report_text: str,
    confidence_note: str,
    reason: str,
) -> tuple[VariableExtraction, list[QAIssue]]:
    description = reason
    issue = QAIssue(
        issue_type=QAIssueType.MANUAL_REVIEW,
        variable_name=variable_name,
        description=description,
        severity="medium",
        suggestion="Review the field manually; low-confidence or unanchored ML output was withheld.",
    )
    return (
        VariableExtraction(
            variable_name=variable_name,
            extracted_value=None,
            documentation_status=DocumentationStatus.MANUAL_REVIEW_REQUIRED,
            notes=f"{confidence_note} {description}",
        ),
        [issue],
    )


def _variable_from_prediction(
    prediction: FieldPrediction,
    report_text: str,
) -> tuple[VariableExtraction, list[QAIssue]]:
    issues: list[QAIssue] = []
    variable_name = prediction.variable_name
    decoded_value, forced_status = _decode_label(prediction.label)
    if prediction.score_kind == "decision_margin":
        confidence_note = (
            f"SVM decision margin={prediction.confidence:.3f} (uncalibrated; not a probability)."
        )
    elif prediction.score_kind == "constant":
        confidence_note = (
            "Only one training class was observed; no confidence estimate is available."
        )
    else:
        confidence_note = f"Model probability={prediction.confidence:.3f} (uncalibrated)."
    decisive = _prediction_is_decisive(prediction)

    if forced_status == DocumentationStatus.UNCERTAIN and decoded_value is None:
        return _manual_review_variable(
            variable_name,
            report_text,
            confidence_note,
            "ML predicted uncertainty without a candidate value.",
        )

    if forced_status in {
        DocumentationStatus.NOT_DOCUMENTED,
        DocumentationStatus.CANNOT_BE_ASSIGNED,
        DocumentationStatus.CONFLICTING,
        DocumentationStatus.NEGATED,
    }:
        if not decisive:
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                f"ML special-state prediction was not decisive ({prediction.confidence:.2f}).",
            )

        if forced_status == DocumentationStatus.CONFLICTING:
            matches = _find_all_matches(report_text, PATTERNS[variable_name])
            active, _ = _resolve_current_matches(report_text, matches)
            supported_matches = [
                match
                for match in active
                if evidence_text_supports_value(
                    variable_name,
                    _normalize_value(variable_name, match[1]),
                    report_text[match[2] : match[3]],
                )
            ]
            paired: list[tuple[str, EvidenceSpan]] = []
            seen: set[str] = set()
            groups = _distinct_match_groups(variable_name, supported_matches)
            distinct_matches = [
                _choose_best_match(group, variable_name) or group[0] for group in groups.values()
            ]
            # Nested histology patterns can describe one mention at different
            # levels of detail. One overlapping span cannot establish conflict.
            distinct_matches.sort(key=lambda match: match[3] - match[2], reverse=True)
            for match in distinct_matches:
                candidate_value = _normalize_value(variable_name, match[1])
                key = _conflict_key(variable_name, candidate_value)
                if key in seen:
                    continue
                if any(
                    match[2] < span.end_offset and span.start_offset < match[3]
                    for _, span in paired
                ):
                    continue
                span = _make_evidence(report_text, match[2], match[3])
                if span is None:
                    continue
                seen.add(key)
                paired.append((candidate_value, span))
                if len(paired) >= 4:
                    break
            if len(paired) >= 2:
                alternatives = [value for value, _ in paired]
                conflict_evidence = [span for _, span in paired]
                note = "ML predicted unresolved conflicting documentation."
                issues.append(
                    QAIssue(
                        issue_type=QAIssueType.CONFLICTING,
                        variable_name=variable_name,
                        description=note,
                        severity="high",
                        evidence=conflict_evidence,
                        suggestion="Resolve the alternatives manually; no ML value was selected.",
                    )
                )
                return (
                    VariableExtraction(
                        variable_name=variable_name,
                        extracted_value=None,
                        documentation_status=DocumentationStatus.CONFLICTING,
                        evidence=conflict_evidence,
                        alternatives=alternatives,
                        notes=f"{confidence_note} {note}",
                    ),
                    issues,
                )
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                "ML predicted conflict but could not pair distinct evidence-backed alternatives.",
            )

        status, status_evidence, note = _documented_no_value(variable_name, report_text)
        final_status = forced_status
        evidence = [status_evidence] if status_evidence else None
        if final_status == DocumentationStatus.NEGATED and not evidence:
            matches = _find_all_matches(report_text, PATTERNS[variable_name])
            if matches:
                _, matched_value, start, end = matches[0]
                evidence_span = _negation_evidence(
                    variable_name, matched_value, report_text, start, end
                )
                evidence = [evidence_span] if evidence_span else None
        if final_status == DocumentationStatus.NEGATED and not evidence:
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                "ML predicted negation but no exact negation evidence was found.",
            )
        if final_status == DocumentationStatus.CANNOT_BE_ASSIGNED and not evidence:
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                "ML predicted cannot-be-assigned without exact supporting evidence.",
            )
        if final_status == DocumentationStatus.NOT_DOCUMENTED:
            if status_evidence is not None and status != final_status:
                return _manual_review_variable(
                    variable_name,
                    report_text,
                    confidence_note,
                    "ML predicted not-documented, but the report explicitly supports a different documentation state.",
                )
            matches = _find_all_matches(report_text, PATTERNS[variable_name])
            active, _ = _resolve_current_matches(report_text, matches)
            if active:
                return _manual_review_variable(
                    variable_name,
                    report_text,
                    confidence_note,
                    "ML predicted not-documented, but field mentions are present; no replacement value was inferred.",
                )
        if not evidence_text_supports_status(
            variable_name,
            final_status,
            [span.text for span in evidence or []],
            context_texts=[
                local_evidence_context(report_text, span.start_offset, span.end_offset)
                for span in evidence or []
            ],
        ):
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                "The predicted documentation state was not supported by exact report evidence.",
            )
        issue_type = (
            QAIssueType.NEGATED
            if final_status == DocumentationStatus.NEGATED
            else QAIssueType.MISSING
        )
        issues.append(
            QAIssue(
                issue_type=issue_type,
                variable_name=variable_name,
                description=note,
                severity=(
                    "high"
                    if variable_name in {"histologic_diagnosis", "pathological_n_category"}
                    else "medium"
                ),
                evidence=evidence,
                suggestion="Confirm the documentation manually; do not infer a category.",
            )
        )
        return (
            VariableExtraction(
                variable_name=variable_name,
                extracted_value=None,
                documentation_status=final_status,
                evidence=evidence,
                notes=f"{confidence_note} {note}",
            ),
            issues,
        )

    assert decoded_value is not None
    value, anchor, alternatives = _anchor_value(variable_name, decoded_value, report_text)
    if value is None or anchor is None:
        # Safety gate: never invent values. If the model is indecisive, prefer review.
        if not decisive:
            return _manual_review_variable(
                variable_name,
                report_text,
                confidence_note,
                f"ML prediction was not decisive ({prediction.confidence:.2f}) and no exact anchor was found.",
            )
        note = (
            f"ML predicted '{decoded_value}' but could not anchor an exact evidence span "
            "in the report, so the value was withheld."
        )
        issues.append(
            QAIssue(
                issue_type=QAIssueType.UNSUPPORTED_EVIDENCE,
                variable_name=variable_name,
                description=note,
                severity="critical",
                suggestion="Do not accept unanchored ML values.",
            )
        )
        return (
            VariableExtraction(
                variable_name=variable_name,
                extracted_value=None,
                documentation_status=DocumentationStatus.UNSUPPORTED,
                evidence=None,
                notes=f"{confidence_note} {note}",
            ),
            issues,
        )

    if alternatives:
        return _manual_review_variable(
            variable_name,
            report_text,
            confidence_note,
            "Other current field values are documented; resolve the classifier's prediction manually.",
        )

    # Exact anchoring is the primary safety gate. Low absolute multiclass
    # probabilities are expected on the tiny synthetic training set.
    negation = _negation_evidence(
        variable_name, value, report_text, anchor.start_offset, anchor.end_offset
    )
    if negation is not None:
        note = "ML candidate is explicitly negated in the report."
        issues.append(
            QAIssue(
                issue_type=QAIssueType.NEGATED,
                variable_name=variable_name,
                description=note,
                severity="high" if variable_name == "histologic_diagnosis" else "medium",
                evidence=[negation],
                suggestion="Confirm the negated finding during review.",
            )
        )
        return (
            VariableExtraction(
                variable_name=variable_name,
                extracted_value=None,
                documentation_status=DocumentationStatus.NEGATED,
                evidence=[negation],
                notes=f"{confidence_note} {note}",
            ),
            issues,
        )

    if value in {"pNX", "pTX"}:
        status = DocumentationStatus.CANNOT_BE_ASSIGNED
        note = (
            "Explicit pNX documented; it is distinct from pN0 and from an undocumented pN."
            if value == "pNX"
            else "Explicit pTX documented; no pathological T category was inferred."
        )
        issues.append(
            QAIssue(
                issue_type=QAIssueType.MANUAL_REVIEW,
                variable_name=variable_name,
                description=note,
                severity="medium",
                evidence=[anchor],
                suggestion=(
                    "Retain pNX as explicitly documented; do not convert it to pN0."
                    if value == "pNX"
                    else "Retain pTX as explicitly documented; do not infer pT from size."
                ),
            )
        )
        return (
            VariableExtraction(
                variable_name=variable_name,
                extracted_value=value,
                documentation_status=status,
                evidence=[anchor],
                notes=f"{confidence_note} {note}",
            ),
            issues,
        )

    context = _local_context(report_text, anchor.start_offset, anchor.end_offset)
    uncertain = forced_status == DocumentationStatus.UNCERTAIN or _has_uncertainty(context)
    if uncertain:
        note = "ML value is qualified by uncertainty language or an uncertain gold label."
        issues.append(
            QAIssue(
                issue_type=QAIssueType.UNCERTAIN,
                variable_name=variable_name,
                description=note,
                severity="medium",
                evidence=[anchor],
                suggestion="Review the candidate before acceptance.",
            )
        )
        return (
            VariableExtraction(
                variable_name=variable_name,
                extracted_value=value,
                documentation_status=DocumentationStatus.UNCERTAIN,
                evidence=[anchor],
                notes=f"{confidence_note} {note}",
            ),
            issues,
        )

    note = "ML candidate is anchored to exact report evidence."
    return (
        VariableExtraction(
            variable_name=variable_name,
            extracted_value=value,
            documentation_status=DocumentationStatus.SUPPORTED,
            evidence=[anchor],
            notes=f"{confidence_note} {note}",
        ),
        issues,
    )


def ml_extract(
    report_text: str,
    report_id: str,
    model: PathologyMLExtractor | None = None,
    method: str = "ml",
) -> ExtractionResult:
    """Extract only the selected classifier's predictions, then validate evidence."""

    extractor = model or get_default_ml_extractor(method)
    if extractor.method != method:
        raise MLModelError(f"Requested {method} but received a {extractor.method} model.")
    predictions = extractor.predict_fields(report_text)
    if len(predictions) != len(CORE_VARIABLES) or {p.variable_name for p in predictions} != set(
        CORE_VARIABLES
    ):
        raise MLModelError("ML predictions must contain each core variable exactly once.")
    variables: list[VariableExtraction] = []
    issues: list[QAIssue] = []
    for prediction in predictions:
        variable, field_issues = _variable_from_prediction(prediction, report_text)
        variable.notes = f"{MODEL_LABELS[method]}. {variable.notes or ''}".strip()
        variables.append(variable)
        issues.extend(field_issues)
    priority, reason = _issue_priority(issues)
    return ExtractionResult(
        report_id=report_id,
        method=cast(ModelMethod, method),
        variables=variables,
        qa_issues=issues,
        manual_review_required=priority != "low",
        review_priority=priority,
        review_priority_reason=reason,
        timestamp=datetime.fromisoformat(get_iso_timestamp()),
    )


@lru_cache(maxsize=6)
def _load_cached_ml_extractor(
    method: str,
    path: str,
    mtime_ns: int,
    size: int,
) -> PathologyMLExtractor:
    """Keep only artifacts with the same path and on-disk revision in memory."""

    return PathologyMLExtractor.load(path, method=method)


def get_default_ml_extractor(method: str = "ml") -> PathologyMLExtractor:
    """Load an up-to-date artifact; never train or fall back during app use."""

    path = model_path_for_method(method).resolve()
    try:
        revision = path.stat()
    except FileNotFoundError as error:
        raise MLModelError(
            f"{MODEL_LABELS[method]} artifact is unavailable. Create the local models "
            "with: python scripts/train_ml_model.py"
        ) from error
    except OSError as error:
        raise MLModelError(f"Could not inspect ML artifact {path}.") from error
    return _load_cached_ml_extractor(method, str(path), revision.st_mtime_ns, revision.st_size)


def reset_ml_extractor_cache() -> None:
    """Clear cached model instances."""
    _load_cached_ml_extractor.cache_clear()
