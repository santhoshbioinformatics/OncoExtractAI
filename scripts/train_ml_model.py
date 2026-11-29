#!/usr/bin/env python3
"""Train three local supervised pathology models on the bundled annotations.

Usage:
    python scripts/train_ml_model.py
    python scripts/train_ml_model.py --method svm
    python scripts/train_ml_model.py --method xgboost
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from oncoextract.config import get_settings
from oncoextract.io.artifacts import stage_new_artifact
from oncoextract.logging_config import configure_logging
from oncoextract.models.ml_model import (
    MODEL_METHODS,
    MLModelError,
    PathologyMLExtractor,
    model_path_for_method,
    reset_ml_extractor_cache,
)

logger = logging.getLogger(__name__)


def main() -> int:
    """Train synthetic demonstration models and publish new model artifacts."""
    parser = argparse.ArgumentParser(description="Train the three OncoExtract supervised models.")
    parser.add_argument(
        "--method",
        choices=("all", *MODEL_METHODS),
        default="all",
        help="Model family to train (default: all). 'ml' means logistic regression.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New artifact path within the configured model output directory. Requires one --method.",
    )
    parser.add_argument("--seed", type=int, help="Override the configured training seed.")
    args = parser.parse_args()
    if args.output is not None and args.method == "all":
        parser.error(
            "--output requires --method ml, svm, or xgboost to avoid overwriting model artifacts."
        )
    configure_logging()
    methods = MODEL_METHODS if args.method == "all" else (args.method,)
    step = "validate_targets"
    try:
        settings = get_settings()
        seed = settings.seed if args.seed is None else args.seed
        targets = {
            method: settings.assert_write_path(
                args.output or settings.model_output_dir / model_path_for_method(method).name,
                within=settings.model_output_dir,
            )
            for method in methods
        }
        if any(target.exists() for target in targets.values()):
            raise FileExistsError
        step = "train_and_publish"
        for method, target in targets.items():
            extractor = PathologyMLExtractor(method=method).train(seed=seed)
            with stage_new_artifact(target) as staged:
                extractor.save(staged)
            logger.info(
                "demo_model_saved",
                extra={"method": method, "reports": extractor.metadata["n_reports"], "seed": seed},
            )
    except FileExistsError:
        logger.error("model_output_exists_choose_new_destination", extra={"step": step})
        return 1
    except (MLModelError, OSError, ValueError) as error:
        logger.error(
            "demo_model_training_failed", extra={"step": step, "error_type": type(error).__name__}
        )
        return 1
    finally:
        reset_ml_extractor_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
