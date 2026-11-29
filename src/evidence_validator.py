"""Compatibility alias for :mod:`oncoextract.extraction.evidence_validator`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.extraction.evidence_validator")
