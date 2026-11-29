"""Streamlit UI for the local persistent review workflow."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from oncoextract.config import get_settings
from oncoextract.review.dataset_review import (
    FIELDS,
    STATUSES,
    ReviewAnnotation,
)
from oncoextract.review.service import (
    MachineDraft,
    ReviewConflictError,
    ReviewEdit,
    ReviewError,
    ReviewService,
)


@st.cache_data(max_entries=300)
def read_draft(path: Path, modified: int, _service: ReviewService) -> MachineDraft:
    """Read a machine draft, invalidating the cache when its timestamp changes."""
    return _service.load_draft(path)


@st.cache_data(max_entries=20)
def page_image(source_sha256: str, page: int, _pdf: bytes) -> bytes:
    """Cache a page image under the digest of its validated PDF."""
    return ReviewService.render_page(_pdf, page)


def _editing_snapshot(service: ReviewService, draft: MachineDraft) -> ReviewEdit:
    edit: ReviewEdit | None = st.session_state.get("active_review")
    if edit is None or edit.state["report_id"] != draft["report_id"]:
        edit = service.open_review(draft)
        st.session_state["active_review"] = edit
        st.session_state.pop("review_conflict", None)
    if edit.state["source_sha256"] != draft["source_sha256"]:
        raise ReviewError("The draft source changed. Reopen the report before continuing.")
    return edit


def _reset_edit() -> None:
    st.session_state.pop("active_review", None)
    st.session_state.pop("review_conflict", None)


def main() -> None:
    """Render dataset review using the configured input and review directories."""
    st.set_page_config(page_title="Pathology dataset review", layout="wide")
    st.title("Pathology dataset review")
    st.caption(
        "Verify page text, then annotate four fields. Saved reviews are separate from machine drafts."
    )

    service = ReviewService(get_settings())
    try:
        paths = service.draft_paths()
        saved_status, unreadable = service.status_index()
    except ReviewError as error:
        st.error(str(error))
        st.stop()
    if unreadable:
        st.warning(f"{unreadable} saved review(s) could not be loaded.")
    if not paths:
        st.error("No prepared reports found. Run `oncoextract draft` first.")
        st.stop()
    progress = st.empty()
    reviewer = st.sidebar.text_input("Reviewer name", key="reviewer")
    cohort = st.sidebar.selectbox("Cohort", ["All", "LUAD", "LUSC"])
    queue = st.sidebar.selectbox(
        "Queue", ["All reports", "Not completed", "Needs special attention", "Reviewed"]
    )
    search = st.sidebar.text_input("Find report")
    choices: list[Path] = []
    completed_ids: set[str] = set()
    active_edit: ReviewEdit | None = st.session_state.get("active_review")
    for path in paths:
        try:
            candidate = read_draft(path, service.draft_version(path), service)
        except ReviewError as error:
            st.error(str(error))
            st.stop()
        report_id = candidate["report_id"]
        done = saved_status.get(report_id) == "reviewed"
        if done:
            completed_ids.add(report_id)
        if active_edit is not None and active_edit.state["report_id"] == report_id:
            # Keep the displayed form in its queue even when another session completes it.
            done = active_edit.state["status"] == "reviewed"
        attention = candidate["draft_extraction_error"] or any(
            not page["text"] or "fallback" in page["method"] for page in candidate["pages"]
        )
        if cohort != "All" and cohort != candidate["cohort"]:
            continue
        if search.lower() not in report_id.lower():
            continue
        if (
            (queue == "Reviewed" and not done)
            or (queue == "Not completed" and done)
            or (queue == "Needs special attention" and not attention)
        ):
            continue
        choices.append(path)
    complete = len(completed_ids)
    progress.progress(complete / len(paths), text=f"{complete} of {len(paths)} reports reviewed")
    if not choices:
        if message := st.session_state.pop("save_message", None):
            st.success(message)
        st.info("No reports match these filters.")
        st.stop()
    navigation = st.session_state.pop("review_navigation", None)
    if navigation:
        desired = next((p for p in choices if p.parent.name == navigation.get("report")), None)
        if desired is not None:
            st.session_state["selected_report"] = desired
        if "stage" in navigation:
            st.session_state["review_stage"] = navigation["stage"]
        if "page" in navigation:
            st.session_state[f"page_{navigation['report']}"] = navigation["page"]
    if st.session_state.get("selected_report") not in choices:
        st.session_state["selected_report"] = choices[0]
    selected = st.sidebar.selectbox(
        "Report", choices, format_func=lambda p: p.parent.name, key="selected_report"
    )
    if selected is None:
        st.stop()
    try:
        draft = read_draft(selected, service.draft_version(selected), service)
        rid = draft["report_id"]
        source = service.load_pdf(draft)
        edit = _editing_snapshot(service, draft)
    except ReviewError as error:
        st.error(str(error))
        st.stop()
    state = edit.state
    st.subheader(rid)
    if message := st.session_state.pop("save_message", None):
        st.success(message)
    st.caption(
        f"Saved pages: {sum(p['verified'] for p in state['pages'])}/{len(state['pages'])} · Report: {state['status'].replace('_', ' ')}"
    )
    st.caption("Save each form before changing pages or reports.")
    if draft["draft_extraction_error"]:
        st.warning("Automatic field suggestions failed validation. Annotate this report manually.")
    stage = st.radio(
        "Review step",
        ["1. Verify page text", "2. Annotate fields"],
        horizontal=True,
        key="review_stage",
    )
    revision_key = f"{rid}_{state['revision']}_{edit.sha256 or 'new'}"
    try:
        if stage == "1. Verify page text":
            number = st.selectbox("Page", range(1, len(state["pages"]) + 1), key=f"page_{rid}")
            if number is None:
                st.stop()
            index = number - 1
            left, right = st.columns(2)
            with left:
                st.image(
                    page_image(draft["source_sha256"], index, source.payload),
                    alt=f"Original PDF, page {number}",
                )
                st.download_button(
                    "Download original PDF", source.payload, source.filename, mime="application/pdf"
                )
            with right:
                st.caption(f"Extraction: {draft['pages'][index]['method']}")
                if not state["pages"][index]["text"]:
                    st.warning(
                        "No text was extracted. Transcribe the page, or verify that it is genuinely blank."
                    )
                with st.form(f"text_{revision_key}_{index}"):
                    text = st.text_area(
                        "Corrected page text", state["pages"][index]["text"], height=500
                    )
                    verified = st.checkbox(
                        "I checked this entire page against the PDF",
                        state["pages"][index]["verified"],
                    )
                    if st.form_submit_button("Save page"):
                        updated = service.save_page(edit, index, text, verified, reviewer)
                        _reset_edit()
                        st.session_state["save_message"] = f"Page {number} saved successfully."
                        if verified:
                            remaining = [
                                i + 1 for i, p in enumerate(updated["pages"]) if not p["verified"]
                            ]
                            st.session_state["review_navigation"] = {
                                "report": rid,
                                "stage": "1. Verify page text"
                                if remaining
                                else "2. Annotate fields",
                                **(
                                    {
                                        "page": next(
                                            (n for n in remaining if n > number), remaining[0]
                                        )
                                    }
                                    if remaining
                                    else {}
                                ),
                            }
                        st.rerun()
        else:
            if not all(p["verified"] for p in state["pages"]):
                st.warning(
                    "Verify all pages first. You can save annotation work, but cannot complete this report yet."
                )
            with st.expander("Reviewed text — copy exact evidence from here"):
                for number, p in enumerate(state["pages"], 1):
                    st.markdown(f"**Page {number}**")
                    st.text(p["text"])
            show = st.checkbox("Show unverified machine suggestions")
            if show:
                for a in draft["annotations"]:
                    st.write(a["variable_name"], a.get("draft"))
            with st.form(f"fields_{revision_key}"):
                annotations: dict[str, ReviewAnnotation] = {}
                for name in FIELDS:
                    prior = state["annotations"][name]
                    st.markdown(f"#### {name.replace('_', ' ').capitalize()}")
                    annotations[name] = {
                        "value": st.text_input(
                            "Verified value", prior["value"], key=f"{revision_key}_{name}_v"
                        ),
                        "status": st.selectbox(
                            "Documentation status",
                            STATUSES,
                            index=STATUSES.index(prior["status"]),
                            key=f"{revision_key}_{name}_s",
                        ),
                        "page": st.number_input(
                            "Evidence page",
                            min_value=1,
                            max_value=len(state["pages"]),
                            value=prior["page"],
                            key=f"{revision_key}_{name}_p",
                        ),
                        "quote": st.text_area(
                            "Exact evidence quote", prior["quote"], key=f"{revision_key}_{name}_q"
                        ),
                        "notes": st.text_area(
                            "Review notes / alternatives",
                            prior["notes"],
                            key=f"{revision_key}_{name}_n",
                        ),
                    }
                st.caption(
                    "Do not infer pT from size or pN from node counts. For conflicts, quote all alternatives with their surrounding context."
                )
                save = st.form_submit_button("Save work in progress")
                finish = st.form_submit_button("Mark report reviewed", type="primary")
                if save or finish:
                    service.save_annotations(edit, annotations, reviewer, complete=finish)
                    _reset_edit()
                    st.session_state["save_message"] = (
                        f"{rid}: {'review completed' if finish else 'annotation work saved'}."
                    )
                    if finish:
                        ordered = (
                            choices[choices.index(selected) + 1 :]
                            + choices[: choices.index(selected)]
                        )
                        following = next(
                            (p for p in ordered if p.parent.name not in completed_ids), None
                        )
                        if following is not None:
                            st.session_state["review_navigation"] = {
                                "report": following.parent.name,
                                "stage": "1. Verify page text",
                            }
                        else:
                            st.session_state["save_message"] += (
                                " No unfinished reports remain in this selection."
                            )
                    st.rerun()
        if state["status"] == "reviewed":
            st.success(
                "Human review complete. Independent adjudication and training export remain separate steps."
            )
            st.download_button(
                "Download saved review",
                json.dumps(state, indent=2),
                f"{rid}_review.json",
                mime="application/json",
            )
    except ReviewConflictError as error:
        st.session_state["review_conflict"] = str(error)
    except ReviewError as error:
        st.error(str(error))
    if conflict := st.session_state.get("review_conflict"):
        st.warning(conflict)
        if st.button("Reload saved review"):
            _reset_edit()
            st.rerun()
