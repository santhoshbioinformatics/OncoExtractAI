"""Native Streamlit controls for an editable report and its saved revision."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from inspect import signature
from pathlib import Path
from typing import Literal

import streamlit as st

from apps.review_app.keyboard import review_shortcuts
from apps.review_app.widgets import select_view
from oncoextract.review.dataset_review import (
    FIELDS,
    STATUSES,
    ReviewAnnotation,
    completion_issues,
    is_ai_assisted_review,
    is_ai_assisted_reviewer,
)
from oncoextract.review.display import variable_label
from oncoextract.review.service import (
    MachineDraft,
    ReviewConflictError,
    ReviewEdit,
    ReviewError,
    ReviewService,
    SourcePDF,
)

PAGE_STEP = "Verify pages"
FIELD_STEP = "Annotate fields"
_SUPPORTS_ALERT_TITLE = "title" in signature(st.warning).parameters
_SUPPORTS_IMAGE_ALT = "alt" in signature(st.image).parameters
_SUPPORTS_STATEFUL_EXPANDER = "on_change" in signature(st.expander).parameters
_AnnotationAttribute = Literal["status", "value", "page", "quote", "notes"]


@dataclass(frozen=True)
class PageChange:
    """A transcription and verification flag that have not yet been saved."""

    index: int
    text: str
    verified: bool


@dataclass
class ReviewEditor:
    """Retain only the selected report and its revision in this session."""

    service: ReviewService
    draft_path: Path
    draft_version: int
    draft: MachineDraft
    edit: ReviewEdit
    generation: int
    actor: str
    inherited_assistance: bool
    pdf: SourcePDF | None = None
    rendered_page: tuple[int, bytes] | None = None
    pending_page: PageChange | None = None
    pending_fields: dict[str, ReviewAnnotation] | None = None
    pending_complete: bool = False
    error: str | None = None
    conflict: str | None = None

    @property
    def prefix(self) -> str:
        """Namespace editor widgets until the user opens a different revision."""
        return f"review_editor_{self.generation}"

    @property
    def dirty(self) -> bool:
        """Return whether the editor holds changes requiring an explicit retry or reload."""
        return self.pending_page is not None or self.pending_fields is not None

    def key(self, *parts: str | int) -> str:
        """Return a stable key for the current editor or one of its inputs."""
        return "_".join([self.prefix, *(str(part) for part in parts)])


EDITOR_STATE_KEY = "selected_review_editor"


def get_editor() -> ReviewEditor | None:
    """Fetch the active editor without loading any other report."""
    editor = st.session_state.get(EDITOR_STATE_KEY)
    return editor if isinstance(editor, ReviewEditor) else None


def open_editor(service: ReviewService, path: Path, actor: str) -> ReviewEditor:
    """Load the selected draft and review, reusing their session-bound versions."""
    active = get_editor()
    if (
        active is not None
        and active.draft_path == path
        and active.service.review_directory == service.review_directory
        and active.service.settings == service.settings
    ):
        if not active.dirty and active.draft_version != service.draft_version(path):
            raise ReviewError("The prepared draft changed. Reload the report before continuing.")
        active.actor = actor
        return active

    modified = service.draft_version(path)
    draft = service.load_draft(path)
    edit = service.open_review(draft)
    inherited_assistance = False
    if service.reviewer is None and not is_ai_assisted_review(edit.state):
        try:
            legacy = service.load_legacy(draft["report_id"])
        except ReviewError:
            legacy = None
        inherited_assistance = legacy is not None and is_ai_assisted_review(legacy.state)
    generation = int(st.session_state.get("_review_editor_generation", 0)) + 1
    editor = ReviewEditor(
        service, path, modified, draft, edit, generation, actor, inherited_assistance
    )
    st.session_state["_review_editor_generation"] = generation
    st.session_state[EDITOR_STATE_KEY] = editor
    return editor


def _reload_editor() -> None:
    st.session_state.pop(EDITOR_STATE_KEY, None)


def _widget_value(editor: ReviewEditor, field: str, attribute: _AnnotationAttribute) -> object:
    annotation = editor.edit.state["annotations"][field]
    return st.session_state.get(editor.key(field, attribute), annotation[attribute])


def _annotation_widgets(editor: ReviewEditor) -> dict[str, ReviewAnnotation]:
    return {
        field: {
            "status": str(_widget_value(editor, field, "status")),
            "value": str(_widget_value(editor, field, "value")),
            "page": int(str(_widget_value(editor, field, "page"))),
            "quote": str(_widget_value(editor, field, "quote")),
            "notes": str(_widget_value(editor, field, "notes")),
        }
        for field in FIELDS
    }


def _save_pending(editor: ReviewEditor) -> None:
    if editor.conflict is not None or not editor.dirty:
        return
    editor.error = None
    try:
        if editor.service.draft_version(editor.draft_path) != editor.draft_version:
            raise ReviewConflictError("The prepared draft changed. Reload it before saving.")
        if page := editor.pending_page:
            previous = editor.edit.state["pages"][page.index]
            if (page.text, page.verified) == (previous["text"], previous["verified"]):
                editor.pending_page = None
                return
            saved = editor.service.save_page(
                editor.edit, page.index, page.text, page.verified, editor.actor
            )
            if page.text != previous["text"]:
                for field in FIELDS:
                    st.session_state.pop(editor.key(field, "status"), None)
        elif editor.pending_fields is not None:
            if editor.pending_complete:
                editor.service.load_pdf(editor.draft)
            saved = editor.service.save_annotations(
                editor.edit, editor.pending_fields, editor.actor, complete=editor.pending_complete
            )
        else:
            return
    except ReviewConflictError as error:
        editor.conflict = str(error)
        return
    except ReviewError as error:
        editor.error = str(error)
        return
    editor.edit = editor.service.bind_saved(saved)
    if editor.pending_complete and saved["status"] == "reviewed":
        st.session_state["review_completion_notice"] = True
    editor.pending_page = None
    editor.pending_fields = None
    editor.pending_complete = False


def _page_changed(editor: ReviewEditor, index: int, changed: Literal["text", "verified"]) -> None:
    stored = editor.edit.state["pages"][index]
    text = str(st.session_state.get(editor.key("text", index), stored["text"]))
    verification_key = editor.key("verified", index)
    verified = bool(st.session_state.get(verification_key, stored["verified"]))
    if changed == "text" and text != stored["text"] and stored["verified"] and verified:
        verified = False
        st.session_state[verification_key] = False
    editor.pending_page = PageChange(index, text, verified)
    _save_pending(editor)


def _fields_changed(editor: ReviewEditor, complete: bool = False) -> None:
    editor.pending_fields = _annotation_widgets(editor)
    editor.pending_complete = complete
    _save_pending(editor)


def _switch_step(editor: ReviewEditor, step: str) -> None:
    if not editor.dirty:
        st.session_state[editor.key("step")] = step


def _move_page(editor: ReviewEditor, number: int) -> None:
    if not editor.dirty:
        st.session_state[editor.key("page")] = number


def _alert(title: str, body: str, *, error: bool = False) -> None:
    render = st.error if error else st.warning
    icon = ":material/error:" if error else ":material/warning:"
    if _SUPPORTS_ALERT_TITLE:
        render(body, title=title, icon=icon)
    else:
        render(f"**{title}**\n\n{body}", icon=icon)


def _save_status(editor: ReviewEditor) -> None:
    if editor.conflict:
        _alert("Revision conflict", editor.conflict)
        st.caption(
            "Your pending edits are still in this editor. Reload to open the latest revision."
        )
        st.button("Reload saved review", key="reload_review", on_click=_reload_editor)
    elif editor.error:
        _alert("Changes could not be saved", editor.error, error=True)
        with st.container(horizontal=True):
            st.button(
                "Try saving again", key="retry_review", on_click=_save_pending, args=(editor,)
            )
            st.button("Reload saved review", key="reload_review", on_click=_reload_editor)
    elif editor.edit.state["revision"]:
        st.badge(
            f"Saved · Revision {editor.edit.state['revision']}",
            color="green",
            icon=":material/check_circle:",
        )
    else:
        st.badge("New review", color="gray", icon=":material/edit:")


def _load_page_image(editor: ReviewEditor, index: int) -> tuple[SourcePDF, bytes]:
    if editor.pdf is None:
        editor.pdf = editor.service.load_pdf(editor.draft)
    if editor.rendered_page is None or editor.rendered_page[0] != index:
        image = editor.service.render_page(editor.pdf.payload, index)
        editor.rendered_page = (index, image)
    return editor.pdf, editor.rendered_page[1]


def _pages(editor: ReviewEditor) -> None:
    state = editor.edit.state
    count = len(state["pages"])
    with st.container(horizontal=True, vertical_alignment="bottom"):
        number = st.selectbox(
            "Page", range(1, count + 1), key=editor.key("page"), disabled=editor.dirty, width=150
        )
        if number is None:
            return
        st.button(
            "Previous page",
            key=editor.key("previous_page"),
            icon=":material/arrow_back:",
            disabled=number == 1 or editor.dirty,
            on_click=_move_page,
            args=(editor, number - 1),
        )
        st.button(
            "Next page",
            key=editor.key("next_page"),
            icon=":material/arrow_forward:",
            icon_position="right",
            disabled=number == count or editor.dirty,
            on_click=_move_page,
            args=(editor, number + 1),
        )
    if not editor.dirty:
        actions = {"fields": partial(_switch_step, editor, FIELD_STEP)}
        if number > 1:
            actions["previous"] = partial(_move_page, editor, number - 1)
        if number < count:
            actions["next"] = partial(_move_page, editor, number + 1)
        review_shortcuts(editor.key("keyboard"), actions)
        st.caption("Keyboard shortcuts · Alt+Shift+← / → changes page · Alt+Shift+F opens fields")
    index = number - 1
    page = state["pages"][index]
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("Original PDF")
        try:
            source, image = _load_page_image(editor, index)
        except ReviewError as error:
            st.error(str(error))
            return
        description = f"Page {number} of the original report PDF."
        if _SUPPORTS_IMAGE_ALT:
            st.image(image, alt=description, width="stretch")
        else:
            st.image(image, caption=description, width="stretch")
        st.download_button(
            "Download original PDF",
            source.payload,
            file_name=source.filename,
            mime="application/pdf",
            key=editor.key("download_pdf"),
            on_click="ignore",
        )
    with right, st.container(border=True):
        st.subheader("Page transcription")
        method = editor.draft["pages"][index]["method"].replace("_", " ")
        st.caption(f"Source text method · {method}")
        if not page["text"]:
            st.warning("The extracted page was blank. Compare it with the PDF before verifying.")
        text_key = editor.key("text", index)
        verify_key = editor.key("verified", index)
        pending = editor.pending_page
        if pending is not None and pending.index == index:
            st.session_state.setdefault(text_key, pending.text)
            st.session_state.setdefault(verify_key, pending.verified)
        st.checkbox(
            "I checked this entire page against the PDF",
            value=page["verified"] if verify_key not in st.session_state else False,
            key=verify_key,
            disabled=not editor.actor.strip(),
            on_change=_page_changed,
            args=(editor, index, "verified"),
        )
        st.text_area(
            "Corrected page text",
            value=page["text"] if text_key not in st.session_state else "",
            height=360,
            key=text_key,
            disabled=not editor.actor.strip(),
            on_change=_page_changed,
            args=(editor, index, "text"),
        )
        st.caption(
            "Text edits reopen verification for this page and reset the four field statuses."
        )


def _field_card(editor: ReviewEditor, field: str, issue: str | None) -> None:
    prior = editor.edit.state["annotations"][field]
    pending = editor.pending_fields
    annotation = pending[field] if pending else prior
    disabled = not editor.actor.strip()
    with st.container(border=True):
        st.subheader(variable_label(field))
        status_key = editor.key(field, "status")
        st.selectbox(
            "Documentation status",
            STATUSES,
            index=STATUSES.index(annotation["status"]) if status_key not in st.session_state else 0,
            format_func=lambda value: value.replace("_", " ").capitalize(),
            key=status_key,
            disabled=disabled,
            on_change=_fields_changed,
            args=(editor,),
        )
        value_key = editor.key(field, "value")
        st.text_input(
            "Verified value",
            value=annotation["value"] if value_key not in st.session_state else "",
            key=value_key,
            disabled=disabled,
            on_change=_fields_changed,
            args=(editor,),
        )
        page_key = editor.key(field, "page")
        st.number_input(
            "Evidence page",
            min_value=1,
            max_value=len(editor.edit.state["pages"]),
            value=max(1, min(annotation["page"], len(editor.edit.state["pages"])))
            if page_key not in st.session_state
            else 1,
            key=page_key,
            disabled=disabled,
            on_change=_fields_changed,
            args=(editor,),
        )
        quote_key = editor.key(field, "quote")
        st.text_area(
            "Exact evidence quote",
            value=annotation["quote"] if quote_key not in st.session_state else "",
            height=90,
            key=quote_key,
            disabled=disabled,
            on_change=_fields_changed,
            args=(editor,),
        )
        notes_key = editor.key(field, "notes")
        st.text_area(
            "Notes or alternatives",
            value=annotation["notes"] if notes_key not in st.session_state else "",
            height=70,
            key=notes_key,
            disabled=disabled,
            on_change=_fields_changed,
            args=(editor,),
        )
        if issue:
            if annotation["status"] == "pending":
                st.caption(issue)
            else:
                st.warning(issue, icon=":material/info:")


def _reference_page(editor: ReviewEditor) -> None:
    pages = editor.edit.state["pages"]
    number = st.selectbox("Reference page", range(1, len(pages) + 1), key=editor.key("reference"))
    if number is not None:
        st.text(pages[number - 1]["text"])


def _fields(editor: ReviewEditor) -> None:
    state = editor.edit.state
    preview = deepcopy(state)
    if editor.pending_fields:
        for name, value in editor.pending_fields.items():
            preview["annotations"][name].update(value)
    issues = completion_issues(preview)
    if not editor.dirty:
        review_shortcuts(
            editor.key("keyboard"), {"pages": partial(_switch_step, editor, PAGE_STEP)}
        )
        st.caption("Keyboard shortcut · Alt+Shift+P opens page verification")
    if page_issue := issues.get("pages"):
        st.warning(page_issue, icon=":material/assignment_late:")
    reference_key = editor.key("reference_expander")
    if _SUPPORTS_STATEFUL_EXPANDER:
        with st.expander(
            "Verified text for evidence",
            icon=":material/description:",
            key=reference_key,
            on_change="rerun",
        ) as reference:
            if reference.open:
                _reference_page(editor)
    elif st.toggle("Show verified text for evidence", key=reference_key):
        _reference_page(editor)
    if editor.draft["annotations"] and st.toggle(
        "Show unverified machine suggestions", key=editor.key("show_machine_suggestions")
    ):
        for item in editor.draft["annotations"]:
            with st.container(border=True):
                st.write(variable_label(item["variable_name"]))
                st.write(item.get("draft"))
    rows = (FIELDS[:2], FIELDS[2:])
    for row in rows:
        for column, field in zip(st.columns(2), row, strict=True):
            with column:
                _field_card(editor, field, issues.get(field))
    st.caption(
        "Use documented pathological T and N categories. Evidence quotes must match exactly once on their page."
    )
    st.button(
        "Mark report complete",
        key="complete_report",
        type="primary",
        icon=":material/check:",
        on_click=_fields_changed,
        args=(editor, True),
        disabled=bool(issues)
        or editor.dirty
        or not editor.actor.strip()
        or state["status"] == "reviewed",
    )
    if issues:
        st.caption(f"{len(issues)} completion requirement(s) still need attention.")


def render_editor(editor: ReviewEditor) -> None:
    """Render page verification or field annotation with revision-safe autosave."""
    state = editor.edit.state
    st.subheader(state["report_id"])
    if (
        editor.inherited_assistance
        or is_ai_assisted_reviewer(editor.actor)
        or is_ai_assisted_review(state)
    ):
        _alert(
            "AI-assisted review",
            "Use these answers as assisted review only. They are excluded from human ground truth.",
        )
    status, step = st.columns([1, 2], vertical_alignment="center")
    with status:
        _save_status(editor)
        if not editor.actor.strip():
            st.caption("Enter your reviewer name to enable editing.")
        else:
            st.caption("Edits save when you leave a field or change a selection.")
    with step:
        selected = select_view(
            "Review step",
            (PAGE_STEP, FIELD_STEP),
            key=editor.key("step"),
            disabled=editor.dirty,
        )
    verified = sum(page["verified"] and bool(page["reviewer"].strip()) for page in state["pages"])
    st.progress(
        verified / len(state["pages"]), text=f"{verified} of {len(state['pages'])} pages verified"
    )
    if editor.draft["draft_extraction_error"]:
        st.warning("Machine suggestions are unavailable. Review this report manually.")
    if selected == FIELD_STEP:
        _fields(editor)
    else:
        _pages(editor)
    if state["status"] == "reviewed":
        st.success("Review complete", icon=":material/check_circle:")
        st.download_button(
            "Download saved review",
            json.dumps(state, indent=2),
            file_name=f"{state['report_id']}_review.json",
            mime="application/json",
            key=editor.key("download_review"),
            on_click="ignore",
        )
