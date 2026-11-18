#!/usr/bin/env python3
"""Train three local supervised pathology models on the bundled annotations.

Usage:
    python scripts/train_ml_model.py
    python scripts/train_ml_model.py --method svm
    python scripts/train_ml_model.py --method xgboost --output /tmp/xgboost.joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml_model import (
    MODEL_LABELS,
    MODEL_METHODS,
    MLModelError,
    PathologyMLExtractor,
    reset_ml_extractor_cache,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the three OncoExtract supervised models.")
    parser.add_argument(
        "--method", choices=("all", *MODEL_METHODS), default="all",
        help="Model family to train (default: all). 'ml' means logistic regression.",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Custom artifact path; requires one explicit --method.",
    )
    parser.add_argument("--seed", type=int, default=13, help="Reproducible training seed.")
    args = parser.parse_args()
    if args.output is not None and args.method == "all":
        parser.error("--output requires --method ml, svm, or xgboost to avoid overwriting model artifacts.")
    methods = MODEL_METHODS if args.method == "all" else (args.method,)
    try:
        for method in methods:
            extractor = PathologyMLExtractor(method=method).train(seed=args.seed)
            path = extractor.save(args.output)
            print(f"Saved {MODEL_LABELS[method]} to {path}")
            print(f"Reports used: {extractor.metadata['n_reports']} (demo/unvalidated)")
            for variable_name, counts in extractor.metadata["label_counts"].items():
                print(f"  {variable_name}: {counts}")
    except MLModelError as error:
        parser.exit(1, f"Training failed: {error}\n")
    finally:
        reset_ml_extractor_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
