"""Compatibility alias for :mod:`oncoextract.io.report_input`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.io.report_input")
