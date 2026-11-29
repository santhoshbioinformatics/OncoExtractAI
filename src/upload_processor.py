"""Compatibility alias for :mod:`oncoextract.io.upload_processor`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("oncoextract.io.upload_processor")
