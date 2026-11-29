"""Compatibility alias for :mod:`oncoextract.utils`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.utils")
