"""Compatibility imports for the original checkout-based `src` package."""

import sys
from importlib.util import find_spec
from pathlib import Path

__version__ = "0.1.0"

# Older Streamlit launch commands also work before an editable install.
if find_spec("oncoextract") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
