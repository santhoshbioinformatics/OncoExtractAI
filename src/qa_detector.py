"""Compatibility alias for :mod:`oncoextract.extraction.qa_detector`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.extraction.qa_detector")
