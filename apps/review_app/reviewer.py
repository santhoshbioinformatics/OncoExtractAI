"""Streamlit UI for the local persistent review workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pymupdf
import streamlit as st

from oncoextract.config import get_settings
from oncoextract.review.dataset_review import (
    FIELDS,
    STATUSES,
    ReviewAnnotation,
    ReviewDraft,
    ReviewState,
    new_review,
    save_review,
    update_page,
    validate_completion,
)


@st.cache_data(max_entries=300)
def read_draft(path: str, modified: int) -> dict[str, Any]:
    """Read a machine draft, invalidating the cache when its timestamp changes."""
    return cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))


@st.cache_data(max_entries=20)
def page_image(path: str, modified: int, page: int) -> bytes:
    """Render the selected PDF page and cache it by source timestamp."""
    with pymupdf.open(path) as pdf:
        return pdf[page].get_pixmap(dpi=140, alpha=False).tobytes("png")


def _load_saved_reviews(legacy_dir: Path, review_dir: Path) -> dict[str, ReviewState]:
    paths = {path.stem: path for path in legacy_dir.glob("*.json")}
    paths.update({path.stem: path for path in review_dir.glob("*.json")})
    return {
        report_id: cast(ReviewState, json.loads(path.read_text(encoding="utf-8")))
        for report_id, path in paths.items()
    }


def main() -> None:
    """Render dataset review using the configured input and review directories."""
    st.set_page_config(page_title="Pathology dataset review", layout="wide")
    st.title("Pathology dataset review")
    st.caption(
        "Verify page text, then annotate four fields. Saved reviews are separate from machine drafts."
    )

    settings = get_settings()
    draft_paths = {
        path.parent.name: path for path in settings.draft_output_dir.glob("*/*/draft.json")
    }
    draft_paths.update(
        {path.parent.name: path for path in settings.draft_dir.glob("*/*/draft.json")}
    )
    paths = sorted(draft_paths.values(), key=lambda path: path.parts[-3:])
    if not paths:
        st.error("No prepared reports found. Run scripts/prepare_review_dataset.py first.")
        st.stop()
    try:
        saved = _load_saved_reviews(settings.legacy_review_dir, settings.review_dir)
    except (OSError, ValueError):
        st.error("Saved reviews could not be loaded. Check the configured review directories.")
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
    for path in paths:
        try:
            candidate = read_draft(str(path), path.stat().st_mtime_ns)
        except (OSError, ValueError):
            st.error("A machine draft could not be loaded. Check the configured draft directory.")
            st.stop()
        report_id = candidate["report_id"]
        prior_review = saved.get(report_id)
        done = prior_review is not None and prior_review["status"] == "reviewed"
        if done:
            completed_ids.add(report_id)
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
        draft = read_draft(str(selected), selected.stat().st_mtime_ns)
        rid: str = draft["report_id"]
        target = settings.review_destination(rid)
        pdf_path = settings.resolve_pdf(draft["source_pdf"])
        pdf_bytes = pdf_path.read_bytes()
    except (OSError, ValueError):
        st.error("The selected report could not be opened from the configured directories.")
        st.stop()
    baseline = settings.legacy_review_dir / f"{rid}.json"
    state = saved[rid] if rid in saved else new_review(cast(ReviewDraft, draft))
    if (
        state["source_sha256"] != draft["source_sha256"]
        or hashlib.sha256(pdf_bytes).hexdigest() != draft["source_sha256"]
    ):
        st.error("Source PDF changed. Reconcile preparation and review files before continuing.")
        st.stop()
    st.subheader(rid)
    if message := st.session_state.pop("save_message", None):
        st.success(message)
    st.caption(
        f"Saved pages: {sum(p['verified'] for p in state['pages'])}/{len(state['pages'])} · Report: {state['status'].replace('_', ' ')}"
    )
    st.caption(
        "Save each form before changing pages or reports. This local tool is intended for one reviewer at a time."
    )
    if draft["draft_extraction_error"]:
        st.warning("Automatic field suggestions failed validation. Annotate this report manually.")
    stage = st.radio(
        "Review step",
        ["1. Verify page text", "2. Annotate fields"],
        horizontal=True,
        key="review_stage",
    )
    revision_key = f"{rid}_{state['revision']}"
    try:
        if stage == "1. Verify page text":
            number = st.selectbox("Page", range(1, len(state["pages"]) + 1), key=f"page_{rid}")
            if number is None:
                st.stop()
            index = number - 1
            left, right = st.columns(2)
            with left:
                st.image(
                    page_image(str(pdf_path), pdf_path.stat().st_mtime_ns, index),
                    alt=f"Original PDF, page {number}",
                )
                st.download_button(
                    "Download original PDF", pdf_bytes, pdf_path.name, mime="application/pdf"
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
                        updated = update_page(state, index, text, verified, reviewer)
                        save_review(
                            target,
                            updated,
                            state["revision"],
                            reviewer,
                            f"Saved page {number}",
                            baseline_path=baseline,
                        )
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
                    state["annotations"] = annotations
                    state["status"] = "in_progress"
                    if finish:
                        state["evidence"] = validate_completion(state)
                        state["status"] = "reviewed"
                    else:
                        state.pop("evidence", None)
                    save_review(
                        target,
                        state,
                        state["revision"],
                        reviewer,
                        "Completed review" if finish else "Saved annotations",
                        baseline_path=baseline,
                    )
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
    except ValueError as error:
        st.error(str(error))
    except OSError:
        st.error("The report or review could not be accessed. Check the configured directories.")
