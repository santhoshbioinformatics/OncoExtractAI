"""Integration checks for the three-model extraction and provenance contract."""

import pytest

from src.ml_model import MODEL_METHODS
from src.utils import load_synthetic_reports
from src.workflow import ExtractionPipelineError, run_all_pipelines, run_extraction_pipeline


@pytest.mark.parametrize("method", ["baseline", "evidence_first", "unknown"])
def test_retired_and_unknown_methods_cannot_run(method):
    with pytest.raises(ExtractionPipelineError, match="Unsupported extraction method"):
        run_extraction_pipeline({"report_id": "RETIRED", "text": "pT2a pN0."}, method)


def test_all_models_use_same_report_and_distinct_artifact_provenance(demo_model_artifacts):
    report = load_synthetic_reports()[0]
    results = run_all_pipelines(report)
    assert tuple(results) == MODEL_METHODS
    assert len({result.model_version for result in results.values()}) == 3
    assert len({result.source_report_digest for result in results.values()}) == 1
    for method, result in results.items():
        assert result.method == method
        assert result.report_id == report["report_id"]
        assert result.model_version.startswith({
            "ml": "tfidf-logreg-sha256:",
            "svm": "tfidf-svm-sha256:",
            "xgboost": "tfidf-xgboost-sha256:",
        }[method])
        for variable in result.variables:
            for span in variable.evidence or []:
                assert report["text"][span.start_offset:span.end_offset] == span.text
