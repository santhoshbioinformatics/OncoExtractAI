"""Native review navigation for Streamlit installations with different widget APIs."""

from inspect import signature
from typing import Literal

import streamlit as st

_SUPPORTS_REQUIRED_SELECTION = "required" in signature(st.segmented_control).parameters


def select_view(
    label: str,
    options: tuple[str, str],
    *,
    key: str,
    disabled: bool = False,
    label_visibility: Literal["visible", "collapsed"] = "visible",
) -> str:
    """Keep one of the two review views selected on both widget APIs."""
    if _SUPPORTS_REQUIRED_SELECTION:
        selected = st.segmented_control(
            label,
            options,
            default=options[0],
            required=True,
            key=key,
            disabled=disabled,
            label_visibility=label_visibility,
        )
    else:
        selected = st.radio(
            label,
            options,
            key=key,
            disabled=disabled,
            horizontal=True,
            label_visibility=label_visibility,
        )
    return selected if isinstance(selected, str) else options[0]
