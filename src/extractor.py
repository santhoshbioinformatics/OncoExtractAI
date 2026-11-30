"""Compatibility alias for :mod:`oncoextract.extraction.extractor`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.extraction.extractor")
