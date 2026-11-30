"""Compatibility alias for :mod:`oncoextract.ocr.pdf_processor`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.ocr.pdf_processor")
