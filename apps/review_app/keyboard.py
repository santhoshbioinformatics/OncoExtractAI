"""Keyboard actions scoped to the current review workspace."""

from collections.abc import Callable, Mapping

import streamlit as st

_KEYBOARD = st.components.v2.component(
    "oncoextract_review_editor_keyboard",
    html="<span hidden></span>",
    js="""
const controllers = new WeakMap();
const keyActions = {
  ArrowLeft: "previous",
  ArrowRight: "next",
  KeyP: "pages",
  KeyF: "fields",
};

export default function ({ data, parentElement, setTriggerValue }) {
  controllers.get(parentElement)?.abort();
  const controller = new AbortController();
  controllers.set(parentElement, controller);
  const available = new Set(data.actions);
  const editing = "input, textarea, select, [contenteditable], [role=combobox], [role=textbox]";

  parentElement.ownerDocument.addEventListener("keydown", (event) => {
    const action = keyActions[event.code];
    if (
      !parentElement.isConnected || !available.has(action) || event.defaultPrevented ||
      event.isComposing || event.repeat || !event.altKey || !event.shiftKey ||
      event.ctrlKey || event.metaKey
    ) return;
    if (event.composedPath().some((node) => node.matches?.(editing))) return;
    event.preventDefault();
    setTriggerValue("action", action);
  }, { signal: controller.signal });
  return () => controller.abort();
}
""",
)


def review_shortcuts(key: str, actions: Mapping[str, Callable[[], None]]) -> None:
    """Mount editor shortcuts that leave focused input controls alone."""

    def on_action() -> None:
        event = getattr(st.session_state.get(key), "action", None)
        if isinstance(event, str) and (callback := actions.get(event)):
            callback()

    _KEYBOARD(key=key, data={"actions": list(actions)}, on_action_change=on_action)
