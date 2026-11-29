"""Streamlit entry point for the pathology review queue."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from apps.review_app.editor import (
    EDITOR_STATE_KEY,
    FIELD_STEP,
    PAGE_STEP,
    ReviewEditor,
    get_editor,
    open_editor,
    render_editor,
)
from oncoextract.config import get_settings
from oncoextract.review.queue import QueueReport, draft_needs_attention, load_queue
from oncoextract.review.service import ReviewError, ReviewService

_STATUS = {
    "pending": "Pending",
    "in_progress": "In progress",
    "reviewed": "Reviewed",
    "unavailable": "Review unavailable",
}
_ATTENTION = {True: "Needs attention", False: "Clear", None: "Attention not indexed"}


def _filter_queue(rows: tuple[QueueReport, ...], active: ReviewEditor | None) -> list[QueueReport]:
    locked = bool(active and active.dirty)
    cohort = st.sidebar.selectbox(
        "Cohort", ("All cohorts", "LUAD", "LUSC"), key="review_cohort", disabled=locked
    )
    status = st.sidebar.selectbox(
        "Status",
        ("All statuses", "Not completed", *_STATUS.values()),
        key="review_status",
        disabled=locked,
    )
    attention = st.sidebar.selectbox(
        "Special attention",
        ("Any attention status", "Needs attention", "Attention not indexed", "Clear"),
        key="review_attention",
        disabled=locked,
    )
    search = st.sidebar.text_input(
        "Find report", key="review_search", icon=":material/search:", disabled=locked
    )
    needle = (search or "").strip().casefold()
    choices = []
    for row in rows:
        if active is not None and row.draft_path == active.draft_path:
            row = replace(row, attention=draft_needs_attention(active.draft))
            if active.dirty:
                choices.append(row)
                continue
        if cohort != "All cohorts" and cohort != row.cohort:
            continue
        if status == "Not completed" and row.status == "reviewed":
            continue
        if status not in {"All statuses", "Not completed", _STATUS[row.status]}:
            continue
        if attention not in {"Any attention status", _ATTENTION[row.attention]}:
            continue
        if needle not in row.report_id.casefold():
            continue
        choices.append(row)
    return choices


def _display_report(row: QueueReport) -> str:
    return f"{row.report_id} · {_STATUS[row.status]} · {_ATTENTION[row.attention]}"


def _choose_report(choices: list[QueueReport], active: ReviewEditor | None) -> QueueReport | None:
    if not choices:
        return None
    by_id = {row.report_id: row for row in choices}
    current = st.session_state.get("selected_report")
    if active is not None and active.dirty and active.draft["report_id"] in by_id:
        st.session_state["selected_report"] = active.draft["report_id"]
    elif current not in by_id:
        st.session_state["selected_report"] = choices[0].report_id
    selected = st.sidebar.selectbox(
        "Report",
        options=tuple(by_id),
        format_func=lambda report_id: _display_report(by_id[report_id]),
        key="selected_report",
        disabled=bool(active and active.dirty),
    )
    return by_id.get(selected) if selected is not None else None


def main() -> None:
    """Render the shared or independent review queue, or open adjudication."""
    st.set_page_config(
        page_title="Pathology dataset review", page_icon=":material/fact_check:", layout="wide"
    )
    active = get_editor()
    locked = bool(active and active.dirty)
    if active is not None and active.dirty:
        st.session_state["review_view"] = "Review"
        st.session_state["reviewer"] = active.actor
        st.session_state["review_lane"] = "Independent" if active.service.reviewer else "Shared"
        st.session_state[active.key("step")] = (
            PAGE_STEP if active.pending_page is not None else FIELD_STEP
        )
        if active.pending_page is not None:
            st.session_state[active.key("page")] = active.pending_page.index + 1
    st.sidebar.header("Review workspace")
    view = st.sidebar.radio(
        "Workspace", ("Review", "Adjudication"), key="review_view", disabled=locked
    )
    actor = st.sidebar.text_input("Reviewer name", key="reviewer", disabled=locked) or ""
    settings = get_settings()
    if view == "Adjudication":
        from apps.review_app.adjudication import render_adjudication

        render_adjudication(ReviewService(settings), actor)
        return

    st.title("Pathology dataset review")
    if st.session_state.pop("review_completion_notice", False):
        st.toast("Report completed and saved", icon=":material/check_circle:")
    lane = st.sidebar.radio(
        "Review lane",
        ("Shared", "Independent"),
        key="review_lane",
        disabled=locked,
        help="Choose Independent to record your own answers for adjudication.",
    )
    if lane == "Independent" and not actor.strip():
        st.info("Enter your reviewer name to open an independent review lane.")
        return
    service = ReviewService(settings, reviewer=actor if lane == "Independent" else None)
    try:
        snapshot = load_queue(service)
    except ReviewError as error:
        st.error(str(error))
        return
    if not snapshot.reports:
        st.info(
            "No prepared reports found. Run `oncoextract draft` after configuring your source files."
        )
        return
    if active is not None and active.service.review_directory != service.review_directory:
        active = None
    st.sidebar.subheader("Report queue")
    choices = _filter_queue(snapshot.reports, active)
    selected = _choose_report(choices, active)
    complete = sum(row.status == "reviewed" for row in snapshot.reports)
    st.sidebar.progress(
        complete / len(snapshot.reports),
        text=f"{complete} of {len(snapshot.reports)} reports reviewed",
    )
    st.sidebar.caption(f"{len(choices)} reports match these filters.")
    if snapshot.unreadable_reviews:
        st.sidebar.warning(f"{snapshot.unreadable_reviews} saved review(s) could not be loaded.")
    if any(row.attention is None for row in snapshot.reports):
        st.sidebar.caption("Run `oncoextract index` to index attention flags for the full queue.")
    if selected is None:
        st.info("No reports match these filters. Adjust the queue filters to continue.")
        return
    if selected.status == "unavailable":
        st.warning("The saved review for this report is unavailable.")
    try:
        editor = open_editor(service, selected.draft_path, actor)
    except ReviewError as error:
        st.error(str(error))
        if active is not None:
            st.button(
                "Reload selected report",
                key="reload_changed_draft",
                on_click=lambda: st.session_state.pop(EDITOR_STATE_KEY, None),
                disabled=active.dirty,
            )
        return
    render_editor(editor)
