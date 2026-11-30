"""Compatibility alias for :mod:`oncoextract.review.dataset_review`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.review.dataset_review")
