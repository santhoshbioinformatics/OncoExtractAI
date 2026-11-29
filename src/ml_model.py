"""Compatibility alias for :mod:`oncoextract.models.ml_model`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.models.ml_model")
