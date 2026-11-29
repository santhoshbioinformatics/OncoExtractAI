"""Compatibility alias for :mod:`oncoextract.ocr.ocr_service`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.ocr.ocr_service")
