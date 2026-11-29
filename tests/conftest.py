"""Temporary model artifacts for tests that exercise default app entry points."""

import os
from collections.abc import Iterator
from unittest.mock import patch

import pytest

from src.ml_model import MODEL_METHODS, PathologyMLExtractor, reset_ml_extractor_cache


@pytest.fixture(scope="session")
def demo_model_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Provide default model paths using freshly trained synthetic models."""
    model_dir = tmp_path_factory.mktemp("demo-models")
    for method in MODEL_METHODS:
        artifact = model_dir / f"pathology_{method}_extractor.joblib"
        PathologyMLExtractor(method=method).train().save(artifact)
    with patch.dict(os.environ, {"ONCOEXTRACT_MODEL_DIR": str(model_dir)}):
        try:
            yield
        finally:
            reset_ml_extractor_cache()
