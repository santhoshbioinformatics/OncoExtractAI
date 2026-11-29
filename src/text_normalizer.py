"""Compatibility alias for :mod:`oncoextract.ocr.text_normalizer`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.ocr.text_normalizer")
