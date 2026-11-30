"""Compatibility alias for :mod:`oncoextract.review.review_workflow`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.review.review_workflow")
