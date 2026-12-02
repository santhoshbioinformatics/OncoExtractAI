"""Tests for independent supervised models, persistence, and source grounding."""

from __future__ import annotations

import builtins
from unittest.mock import patch

import pytest

from src.ml_model import (
    MODEL_METHODS,
    FieldPrediction,
    MLModelError,
    PathologyMLExtractor,
    _require_xgboost,
    _variable_from_prediction,
    get_default_ml_extractor,
    ml_extract,
    model_path_for_method,
    reset_ml_extractor_cache,
)
from src.schemas import CORE_VARIABLES, DocumentationStatus
from src.workflow import ExtractionPipelineError, run_extraction_pipeline

CLEAN_REPORT = (
    "FINAL DIAGNOSIS:\n"
    "Invasive adenocarcinoma.\n"
    "Tumor size: 3.2 cm in greatest dimension.\n"
    "Pathological T category: pT2a.\n"
    "Pathological N category: pN0."
)
EXPECTED = dict(zip(CORE_VARIABLES, ("Invasive adenocarcinoma", "3.2 cm", "pT2a", "pN0")))


@pytest.fixture(scope="module", params=MODEL_METHODS)
def trained_model(request):
    return PathologyMLExtractor(method=request.param).train()


def _predictions(values=None):
    chosen = {**EXPECTED, **(values or {})}
    return [FieldPrediction(name, chosen[name], 0.99, {chosen[name]: 0.99, "__ABSENT__": 0.01}) for name in CORE_VARIABLES]


def test_each_family_trains_its_own_classifiers(trained_model):
    expected = {"ml": "LogisticRegression", "svm": "LinearSVC", "xgboost": "XGBClassifier"}
    assert trained_model.is_ready
    assert set(trained_model.pipelines) == set(CORE_VARIABLES)
    assert {type(p.named_steps["clf"]).__name__ for p in trained_model.pipelines.values()} == {expected[trained_model.method]}
    assert trained_model.metadata["n_reports"] == 8


def test_each_model_save_load_preserves_predictions(trained_model, tmp_path):
    artifact = trained_model.save(tmp_path / f"{trained_model.method}.joblib")
    restored = PathologyMLExtractor.load(artifact, method=trained_model.method)
    assert restored.method == trained_model.method
    assert restored.predict_fields(CLEAN_REPORT) == trained_model.predict_fields(CLEAN_REPORT)
    wrong_method = "svm" if trained_model.method != "svm" else "ml"
    with pytest.raises(MLModelError, match="method mismatch"):
        PathologyMLExtractor.load(artifact, method=wrong_method)


def test_classifier_predictions_supply_values_without_rule_replacement(trained_model):
    with patch.object(trained_model, "predict_fields", return_value=_predictions()):
        result = ml_extract(CLEAN_REPORT, "SUPPORTED", model=trained_model, method=trained_model.method)
    assert result.method == trained_model.method
    assert {v.variable_name: v.extracted_value for v in result.variables} == EXPECTED
    for variable in result.variables:
        assert variable.evidence
        for span in variable.evidence:
            assert CLEAN_REPORT[span.start_offset:span.end_offset] == span.text

    # The source still explicitly states 3.2 cm, but the model now predicts a
    # different value. A hidden rule extractor must never return 3.2 instead.
    with patch.object(trained_model, "predict_fields", return_value=_predictions({"tumor_size": "9.9 cm"})):
        changed = ml_extract(CLEAN_REPORT, "WITHHELD", model=trained_model, method=trained_model.method)
    tumor = next(v for v in changed.variables if v.variable_name == "tumor_size")
    assert tumor.extracted_value is None
    assert tumor.documentation_status == DocumentationStatus.UNSUPPORTED
    assert "9.9 cm" in tumor.notes


def test_unseen_numeric_value_is_not_extracted_by_a_hidden_rule_model(trained_model):
    report = "Invasive adenocarcinoma. Tumor size: 6.7 cm. Pathologic stage: pT4 pN2."
    assert "6.7 cm" not in trained_model.metadata["class_labels"]["tumor_size"]
    result = ml_extract(report, "UNSEEN", model=trained_model, method=trained_model.method)
    tumor = next(v for v in result.variables if v.variable_name == "tumor_size")
    assert tumor.extracted_value is None
    assert result.manual_review_required


def test_unrelated_text_never_returns_invented_values(trained_model):
    report = "Administrative note: the appointment will be rescheduled."
    result = ml_extract(report, "NO-PATHOLOGY", model=trained_model, method=trained_model.method)
    assert all(variable.extracted_value is None for variable in result.variables)
    assert result.manual_review_required


def test_scores_preserve_their_actual_meaning(trained_model):
    predictions = trained_model.predict_fields(CLEAN_REPORT)
    if trained_model.method == "svm":
        assert all(p.score_kind == "decision_margin" and not p.probabilities and p.decision_scores for p in predictions)
        result = ml_extract(CLEAN_REPORT, "SVM-SCORES", model=trained_model, method="svm")
        assert all("not a probability" in v.notes for v in result.variables)
    else:
        assert all(p.score_kind == "probability" and sum(p.probabilities.values()) == pytest.approx(1.0) for p in predictions)
    # XGBoost's integer training targets must be decoded back to field labels.
    for prediction in predictions:
        assert prediction.label in trained_model.metadata["class_labels"][prediction.variable_name]


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_single_class_training_does_not_fabricate_contrasting_annotations(method):
    reports = [{"report_id": f"ONE-{i}", "text": CLEAN_REPORT} for i in range(2)]
    gold = [
        {"report_id": report["report_id"], "variable_name": name, "gold_value": value, "documentation_status": "supported"}
        for report in reports for name, value in EXPECTED.items()
    ]
    model = PathologyMLExtractor(method=method).train(reports=reports, gold_rows=gold)
    assert set(model.metadata["constant_fields"]) == set(CORE_VARIABLES)
    assert all(len(counts) == 1 and sum(counts.values()) == 2 for counts in model.metadata["label_counts"].values())
    predictions = model.predict_fields(CLEAN_REPORT)
    assert {p.variable_name: p.label for p in predictions} == EXPECTED
    assert all(p.score_kind == "constant" and not p.probabilities for p in predictions)


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_missing_artifact_does_not_train_or_fall_back(method, tmp_path):
    missing = tmp_path / "missing.joblib"
    reset_ml_extractor_cache()
    try:
        with patch("src.ml_model.model_path_for_method", return_value=missing), patch.object(PathologyMLExtractor, "train", side_effect=AssertionError("runtime training")):
            with pytest.raises(MLModelError, match=r"python scripts/train_ml_model\.py"):
                get_default_ml_extractor(method)
            with pytest.raises(ExtractionPipelineError, match=r"python scripts/train_ml_model\.py"):
                run_extraction_pipeline({"report_id": "NO-MODEL", "text": CLEAN_REPORT}, method)
        assert not missing.exists()
    finally:
        reset_ml_extractor_cache()


def test_legacy_hybrid_artifact_requires_explicit_retraining(tmp_path):
    import joblib
    artifact = tmp_path / "retired.joblib"
    joblib.dump({"pipelines": {}, "metadata": {"model_name": "pathology_hybrid_evidence_tfidf_v2"}}, artifact)
    with pytest.raises(MLModelError, match="retired hybrid format"):
        PathologyMLExtractor.load(artifact)


def test_xgboost_missing_dependency_has_an_actionable_error():
    original_import = builtins.__import__
    def import_without_xgboost(name, *args, **kwargs):
        if name == "xgboost":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)
    with patch("builtins.__import__", side_effect=import_without_xgboost):
        with pytest.raises(MLModelError, match="pip install -r requirements.txt"):
            _require_xgboost()


def test_default_artifact_paths_are_distinct():
    assert len({model_path_for_method(method) for method in MODEL_METHODS}) == 3
    with pytest.raises(MLModelError, match="Unsupported"):
        model_path_for_method("baseline")


@pytest.mark.parametrize("field,text", [
    ("pathological_n_category", "No regional lymph nodes were submitted for evaluation."),
    ("pathological_t_category", "Pathological T category cannot be assigned because no invasive tumor is identified."),
    ("tumor_size", "No invasive tumor is identified for measurement."),
])
def test_absent_prediction_cannot_erase_an_explicit_other_documentation_state(field, text):
    prediction = FieldPrediction(field, "__ABSENT__", 0.99, {"__ABSENT__": 0.99})
    variable, issues = _variable_from_prediction(prediction, text)
    assert variable.documentation_status == DocumentationStatus.MANUAL_REVIEW_REQUIRED
    assert variable.extracted_value is None
    assert issues


@pytest.mark.parametrize("field,value,text", [
    ("pathological_n_category", "pN0", "Pathological N category: pN0a."),
    ("tumor_size", "2.8 cm", "PRELIMINARY DIAGNOSIS:\nTumor size: 2.8 cm.\nREVISED FINAL DIAGNOSIS:\nTumor size: 4.1 cm."),
])
def test_predicted_value_cannot_recover_an_invalid_prefix_or_superseded_mention(field, value, text):
    variable, _ = _variable_from_prediction(FieldPrediction(field, value, 0.99, {value: 0.99}), text)
    assert variable.extracted_value is None


def test_model_cache_follows_artifact_changes_and_detects_deletion(trained_model, tmp_path):
    artifact = trained_model.save(tmp_path / "cached.joblib")
    reset_ml_extractor_cache()
    try:
        with patch("src.ml_model.model_path_for_method", return_value=artifact):
            original = get_default_ml_extractor(trained_model.method)
            assert get_default_ml_extractor(trained_model.method) is original
            replacement = PathologyMLExtractor(
                method=trained_model.method,
                pipelines=trained_model.pipelines,
                metadata={**trained_model.metadata, "training_revision": "second-run"},
            )
            replacement.save(artifact)
            reloaded = get_default_ml_extractor(trained_model.method)
            assert reloaded is not original
            assert reloaded.metadata["training_revision"] == "second-run"
            artifact.unlink()
            with pytest.raises(MLModelError, match="artifact is unavailable"):
                get_default_ml_extractor(trained_model.method)
    finally:
        reset_ml_extractor_cache()


@pytest.mark.parametrize("text", [
    "Histologic type: Squamous cell carcinoma, keratinizing.",
    "Invasive adenocarcinoma with lepidic growth pattern.",
    "Histologic type: Minimally invasive adenocarcinoma.",
])
def test_conflict_prediction_requires_distinct_nonoverlapping_histology_mentions(text):
    prediction = FieldPrediction("histologic_diagnosis", "__CONFLICT__", 0.99, {"__CONFLICT__": 0.99})
    variable, _ = _variable_from_prediction(prediction, text)
    assert variable.documentation_status == DocumentationStatus.MANUAL_REVIEW_REQUIRED
    assert variable.alternatives == []


def test_conflict_prediction_can_be_validated_by_two_distinct_mentions():
    text = "One section states invasive adenocarcinoma. Another states squamous cell carcinoma."
    prediction = FieldPrediction("histologic_diagnosis", "__CONFLICT__", 0.99, {"__CONFLICT__": 0.99})
    variable, _ = _variable_from_prediction(prediction, text)
    assert variable.documentation_status == DocumentationStatus.CONFLICTING
    assert len(variable.alternatives) == len(variable.evidence) == 2


def test_conflict_prediction_with_unpaired_size_evidence_requires_manual_review():
    text = "Tumor size: 2 cm.\nMaximum tumor dimension: 4 cm."
    prediction = FieldPrediction("tumor_size", "__CONFLICT__", 0.99, {"__CONFLICT__": 0.99})
    variable, issues = _variable_from_prediction(prediction, text)

    assert variable.documentation_status == DocumentationStatus.MANUAL_REVIEW_REQUIRED
    assert variable.extracted_value is None
    assert variable.alternatives == []
    assert issues


def test_conflict_prediction_uses_supported_match_for_a_repeated_alternative():
    text = "Tumor size: 2 cm.\nMaximum tumor dimension: 4 cm.\nTumor size: 4 cm."
    prediction = FieldPrediction("tumor_size", "__CONFLICT__", 0.99, {"__CONFLICT__": 0.99})
    variable, _ = _variable_from_prediction(prediction, text)

    assert variable.documentation_status == DocumentationStatus.CONFLICTING
    assert set(variable.alternatives) == {"2 cm", "4 cm"}
    assert len(variable.evidence) == 2
    assert all(text[span.start_offset:span.end_offset] == span.text for span in variable.evidence)


def test_pipeline_withholds_a_conflict_without_paired_size_evidence(trained_model):
    text = "Tumor size: 2 cm.\nMaximum tumor dimension: 4 cm."
    with patch.object(
        trained_model,
        "predict_fields",
        return_value=_predictions({"tumor_size": "__CONFLICT__"}),
    ):
        result = run_extraction_pipeline(
            {"report_id": "SYN-CONFLICT-EVIDENCE", "text": text},
            trained_model.method,
            model=trained_model,
            model_version="synthetic-regression",
        )

    tumor = next(variable for variable in result.variables if variable.variable_name == "tumor_size")
    assert tumor.documentation_status == DocumentationStatus.MANUAL_REVIEW_REQUIRED
    assert tumor.extracted_value is None
    assert result.manual_review_required
