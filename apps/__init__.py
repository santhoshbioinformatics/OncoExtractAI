"""Streamlit entry points for the research demo and dataset reviewer."""

from importlib.util import find_spec

# The legacy launch commands also work from a checkout before an editable install.
if find_spec("oncoextract") is None:
    import src as src
