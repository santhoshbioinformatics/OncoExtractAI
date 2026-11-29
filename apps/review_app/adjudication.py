"""Compare independent review snapshots and export finalized labels."""

from __future__ import annotations

import streamlit as st

from oncoextract.review.adjudication import AdjudicationService, CandidateReview, DecisionSource
from oncoextract.review.dataset_review import (
    FIELDS,
    ReviewAnnotation,
    is_ai_assisted_reviewer,
    reviewer_identity,
)
from oncoextract.review.display import variable_label
from oncoextract.review.service import ReviewError, ReviewService

_SOURCES: tuple[DecisionSource, DecisionSource] = ("first", "second")


def _answer(answer: ReviewAnnotation) -> None:
    st.badge(answer["status"].replace("_", " ").capitalize())
    st.text(answer["value"] or "No value recorded", width="stretch")
    if answer["quote"]:
        st.caption(f"Exact evidence · page {answer['page']}")
        st.text(answer["quote"], width="stretch")
    if answer["notes"]:
        st.caption("Notes")
        st.text(answer["notes"], width="stretch")


def _render_export(adjudication: AdjudicationService) -> None:
    if not (report_ids := adjudication.finalized_report_ids()):
        st.info("Finalize a comparison to make its labels available for export.")
        return

    report = st.selectbox(
        "Labels to export",
        [None, *report_ids],
        format_func=lambda value: "All finalized reports" if value is None else value,
        key="adjudication_export_scope",
        accept_new_options=False,
    )
    export_key = (str(adjudication.settings.adjudication_dir), report, tuple(report_ids))
    if st.button("Prepare JSON", icon=":material/inventory_2:", key="adjudication_prepare_export"):
        st.session_state.pop("adjudication_export", None)
        data = adjudication.export_json(report)
        st.session_state["adjudication_export"] = (export_key, data)

    prepared: tuple[tuple[str, str | None, tuple[str, ...]], str] | None = st.session_state.get(
        "adjudication_export"
    )
    if prepared is not None and prepared[0] == export_key:
        st.download_button(
            "Download final labels",
            data=prepared[1],
            file_name="adjudicated-labels.json",
            mime="application/json",
            icon=":material/download:",
            on_click="ignore",
        )


def _pin_pair(
    service: ReviewService, report: str, first: CandidateReview, second: CandidateReview
) -> tuple[CandidateReview, CandidateReview, bool]:
    key = (
        str(service.settings.review_dir),
        report,
        reviewer_identity(first.reviewer),
        reviewer_identity(second.reviewer),
    )
    pinned: tuple[tuple[str, ...], CandidateReview, CandidateReview] | None = st.session_state.get(
        "adjudication_pair"
    )
    if pinned is None or pinned[0] != key:
        st.session_state["adjudication_pair"] = (key, first, second)
        return first, second, False
    prior_first, prior_second = pinned[1:]
    stale = (prior_first.snapshot.sha256, prior_second.snapshot.sha256) != (
        first.snapshot.sha256,
        second.snapshot.sha256,
    )
    return prior_first, prior_second, stale


def _compare_transcripts(first: CandidateReview, second: CandidateReview, key: str) -> bool:
    pages_a = first.snapshot.state["pages"]
    pages_b = second.snapshot.state["pages"]
    identical = [page["text"] for page in pages_a] == [page["text"] for page in pages_b]
    if identical:
        st.caption("Both reviewers verified identical page text.")
    elif st.toggle("Compare verified page text", key=f"adjudication_transcript_preview_{key}"):
        number = st.number_input(
            "Page to compare",
            min_value=1,
            max_value=max(len(pages_a), len(pages_b)),
            step=1,
            key=f"adjudication_transcript_page_{key}",
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.caption("Reviewer A")
            st.text(
                pages_a[number - 1]["text"] if number <= len(pages_a) else "Page unavailable",
                width="stretch",
            )
        with right:
            st.caption("Reviewer B")
            st.text(
                pages_b[number - 1]["text"] if number <= len(pages_b) else "Page unavailable",
                width="stretch",
            )
    return identical


def _compare_fields(
    first: CandidateReview, second: CandidateReview, key: str, editable: bool
) -> dict[str, DecisionSource]:
    selected: dict[str, DecisionSource] = {}
    for field in FIELDS:
        label = variable_label(field)
        first_answer = first.snapshot.state["annotations"][field]
        second_answer = second.snapshot.state["annotations"][field]
        identical = first_answer == second_answer
        with st.container(border=True):
            st.markdown(f"#### {label}")
            if not identical:
                st.badge("Answers differ", color="orange")
            left, right = st.columns(2, gap="large")
            with left:
                st.caption("Reviewer A")
                _answer(first_answer)
            with right:
                st.caption("Reviewer B")
                _answer(second_answer)
            if editable:
                choice = st.radio(
                    f"Final answer for {label.lower()}",
                    _SOURCES,
                    index=0 if identical else None,
                    format_func=lambda source: (
                        "Use reviewer A" if source == "first" else "Use reviewer B"
                    ),
                    key=f"adjudication_{key}_{field}",
                    horizontal=True,
                )
                if choice is not None:
                    selected[field] = choice
    return selected


def _render_comparison(
    service: ReviewService, adjudication: AdjudicationService, reviewer: str
) -> None:
    report_ids = sorted(set(adjudication.report_ids()) | set(adjudication.finalized_report_ids()))
    if not report_ids:
        st.info("Complete two independent reviews of the same report to start adjudication.")
        return
    report = st.selectbox("Report to adjudicate", report_ids, key="adjudication_report")
    if report is None:
        return

    if (finalized := adjudication.load(report)) is not None:
        st.success("Final labels saved. Open Export labels to download them.")
        for field in FIELDS:
            with st.container(border=True):
                st.markdown(f"#### {variable_label(field)}")
                _answer(finalized.state["annotations"][field])
        return

    candidates = {candidate.reviewer: candidate for candidate in adjudication.candidates(report)}
    if len(candidates) < 2:
        st.info("This report needs two completed independent reviews.")
        return

    left, right = st.columns(2)
    first_name = left.selectbox("Reviewer A", list(candidates), key=f"adjudication_first_{report}")
    second_name = right.selectbox(
        "Reviewer B",
        [name for name in candidates if name != first_name],
        key=f"adjudication_second_{report}",
    )
    if first_name is None or second_name is None or first_name == second_name:
        return
    first, second, stale = _pin_pair(
        service, report, candidates[first_name], candidates[second_name]
    )
    if stale:
        st.warning("A selected review has changed. Reload both reviews before finalizing.")
        if st.button("Reload both reviews", key="adjudication_reload"):
            st.session_state.pop("adjudication_pair", None)
            st.rerun()

    assisted = first.ai_assisted or second.ai_assisted
    if assisted:
        st.warning(
            "One or both reviews have AI-assisted attribution. You can compare their answers here. "
            "Two completed human reviews are required for final labels."
        )
    assisted_adjudicator = is_ai_assisted_reviewer(reviewer)
    if assisted_adjudicator:
        st.warning(
            "You are using an AI-assisted identity. Final human labels require a human adjudicator."
        )
    key = f"{report}_{first.snapshot.sha256}_{second.snapshot.sha256}"
    identical = _compare_transcripts(first, second, key)
    if stale or assisted or assisted_adjudicator:
        _compare_fields(first, second, key, editable=False)
        return

    with st.form(f"adjudication_form_{key}"):
        transcript = st.radio(
            "Authoritative page text",
            _SOURCES,
            index=0 if identical else None,
            format_func=lambda source: "Reviewer A" if source == "first" else "Reviewer B",
            horizontal=True,
            help="Every selected quote must match once on its page in this transcription.",
            key=f"adjudication_transcript_{key}",
        )
        choices = _compare_fields(first, second, key, editable=True)
        if not reviewer.strip():
            st.caption("Enter your name in the sidebar to save final labels.")
        submitted = st.form_submit_button(
            "Save final labels", type="primary", disabled=not reviewer.strip()
        )
        if submitted:
            if transcript is None or len(choices) != len(FIELDS):
                st.error(
                    "Choose the authoritative page text and a final answer for all four fields."
                )
            else:
                adjudication.finalize(
                    report,
                    first,
                    second,
                    transcript=transcript,
                    field_sources=choices,
                    adjudicator=reviewer,
                )
                st.rerun()


def render_adjudication(service: ReviewService, reviewer: str) -> None:
    """Render comparisons and exports for independent reviews in the local workspace."""
    st.header("Adjudication")
    adjudication = AdjudicationService(service.settings)
    view = st.segmented_control(
        "Adjudication view",
        ("Compare reviews", "Export labels"),
        default="Compare reviews",
        required=True,
        label_visibility="collapsed",
        key="adjudication_view",
    )
    try:
        if view == "Export labels":
            _render_export(adjudication)
        else:
            _render_comparison(service, adjudication, reviewer)
    except ReviewError as error:
        st.error(str(error))
