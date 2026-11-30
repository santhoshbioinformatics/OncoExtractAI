"""Compatibility alias for :mod:`oncoextract.evaluation.evaluation`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.evaluation.evaluation")
