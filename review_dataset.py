"""Run: streamlit run review_dataset.py"""
import hashlib
import json
from pathlib import Path

import pymupdf
import streamlit as st

from src.dataset_review import FIELDS, STATUSES, new_review, save_review, update_page, validate_completion

ROOT = Path(__file__).resolve().parent
PREP = ROOT / "outputs/dataset_preparation"
REVIEWS = ROOT / "outputs/human_reviews"
st.set_page_config(page_title="Pathology dataset review", layout="wide")
st.title("Pathology dataset review")
st.caption("Verify page text, then annotate four fields. Saved reviews are separate from machine drafts.")


@st.cache_data(max_entries=300)
def read_draft(path, modified):
    return json.loads(Path(path).read_text())


@st.cache_data(max_entries=20)
def page_image(path, modified, page):
    with pymupdf.open(path) as pdf:
        return pdf[page].get_pixmap(dpi=140, alpha=False).tobytes("png")


paths = sorted(PREP.glob("*/*/draft.json"))
if not paths:
    st.error("No prepared reports found. Run scripts/prepare_review_dataset.py first.")
    st.stop()
saved = {p.stem: json.loads(p.read_text()) for p in REVIEWS.glob("*.json")} if REVIEWS.exists() else {}
complete = sum(r["status"] == "reviewed" for r in saved.values())
st.progress(complete / len(paths), text=f"{complete} of {len(paths)} reports reviewed")
reviewer = st.sidebar.text_input("Reviewer name", key="reviewer")
cohort = st.sidebar.selectbox("Cohort", ["All", "LUAD", "LUSC"])
queue = st.sidebar.selectbox("Queue", ["All reports", "Not completed", "Needs special attention", "Reviewed"])
search = st.sidebar.text_input("Find report")
choices = []
for p in paths:
    d = read_draft(str(p), p.stat().st_mtime_ns)
    done = saved.get(d["report_id"], {}).get("status") == "reviewed"
    attention = d["draft_extraction_error"] or any(not x["text"] or "fallback" in x["method"] for x in d["pages"])
    if cohort != "All" and cohort != d["cohort"]:
        continue
    if search.lower() not in d["report_id"].lower():
        continue
    if (queue == "Reviewed" and not done) or (queue == "Not completed" and done) or (queue == "Needs special attention" and not attention):
        continue
    choices.append(p)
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
selected = st.sidebar.selectbox("Report", choices, format_func=lambda p: p.parent.name, key="selected_report")
draft = read_draft(str(selected), selected.stat().st_mtime_ns)
rid = draft["report_id"]
target = REVIEWS / f"{rid}.json"
state = saved.get(rid, new_review(draft))
pdf_path = ROOT / draft["source_pdf"]
if state["source_sha256"] != draft["source_sha256"] or hashlib.sha256(pdf_path.read_bytes()).hexdigest() != draft["source_sha256"]:
    st.error("Source PDF changed. Reconcile preparation and review files before continuing.")
    st.stop()
st.subheader(rid)
if message := st.session_state.pop("save_message", None):
    st.success(message)
st.caption(f"Saved pages: {sum(p['verified'] for p in state['pages'])}/{len(state['pages'])} · Report: {state['status'].replace('_', ' ')}")
st.caption("Save each form before changing pages or reports. This local tool is intended for one reviewer at a time.")
if draft["draft_extraction_error"]:
    st.warning("Automatic field suggestions failed validation. Annotate this report manually.")
stage = st.radio("Review step", ["1. Verify page text", "2. Annotate fields"], horizontal=True, key="review_stage")
revision_key = f"{rid}_{state['revision']}"
try:
    if stage == "1. Verify page text":
        number = st.selectbox("Page", range(1, len(state["pages"]) + 1), key=f"page_{rid}")
        index = number - 1
        left, right = st.columns(2)
        with left:
            st.image(page_image(str(pdf_path), pdf_path.stat().st_mtime_ns, index))
            st.download_button("Download original PDF", pdf_path.read_bytes(), pdf_path.name, mime="application/pdf")
        with right:
            st.caption(f"Extraction: {draft['pages'][index]['method']}")
            if not state["pages"][index]["text"]:
                st.warning("No text was extracted. Transcribe the page, or verify that it is genuinely blank.")
            with st.form(f"text_{revision_key}_{index}"):
                text = st.text_area("Corrected page text", state["pages"][index]["text"], height=500)
                verified = st.checkbox("I checked this entire page against the PDF", state["pages"][index]["verified"])
                if st.form_submit_button("Save page"):
                    updated = update_page(state, index, text, verified, reviewer)
                    save_review(target, updated, state["revision"], reviewer, f"Saved page {number}")
                    st.session_state["save_message"] = f"Page {number} saved successfully."
                    if verified:
                        remaining = [i + 1 for i, p in enumerate(updated['pages']) if not p['verified']]
                        st.session_state["review_navigation"] = {
                            "report": rid,
                            "stage": "1. Verify page text" if remaining else "2. Annotate fields",
                            **({"page": next((n for n in remaining if n > number), remaining[0])} if remaining else {}),
                        }
                    st.rerun()
    else:
        if not all(p["verified"] for p in state["pages"]):
            st.warning("Verify all pages first. You can save annotation work, but cannot complete this report yet.")
        with st.expander("Reviewed text — copy exact evidence from here"):
            for number, p in enumerate(state["pages"], 1):
                st.markdown(f"**Page {number}**")
                st.text(p["text"])
        show = st.checkbox("Show unverified machine suggestions")
        if show:
            for a in draft["annotations"]:
                st.write(a["variable_name"], a.get("draft"))
        with st.form(f"fields_{revision_key}"):
            annotations = {}
            for name in FIELDS:
                prior = state["annotations"][name]
                st.markdown(f"#### {name.replace('_', ' ').capitalize()}")
                annotations[name] = {
                    "value": st.text_input("Verified value", prior["value"], key=f"{revision_key}_{name}_v"),
                    "status": st.selectbox("Documentation status", STATUSES, index=STATUSES.index(prior["status"]), key=f"{revision_key}_{name}_s"),
                    "page": st.number_input("Evidence page", min_value=1, max_value=len(state["pages"]), value=prior["page"], key=f"{revision_key}_{name}_p"),
                    "quote": st.text_area("Exact evidence quote", prior["quote"], key=f"{revision_key}_{name}_q"),
                    "notes": st.text_area("Review notes / alternatives", prior["notes"], key=f"{revision_key}_{name}_n"),
                }
            st.caption("Do not infer pT from size or pN from node counts. For conflicts, quote all alternatives with their surrounding context.")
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
                save_review(target, state, state["revision"], reviewer, "Completed review" if finish else "Saved annotations")
                st.session_state["save_message"] = f"{rid}: {'review completed' if finish else 'annotation work saved'}."
                if finish:
                    ordered = choices[choices.index(selected) + 1:] + choices[:choices.index(selected)]
                    following = next((p for p in ordered if saved.get(p.parent.name, {}).get('status') != 'reviewed'), None)
                    if following is not None:
                        st.session_state["review_navigation"] = {"report": following.parent.name, "stage": "1. Verify page text"}
                    else:
                        st.session_state["save_message"] += " No unfinished reports remain in this selection."
                st.rerun()
    if state["status"] == "reviewed":
        st.success("Human review complete. Independent adjudication and training export remain separate steps.")
        st.download_button("Download saved review", json.dumps(state, indent=2),
                           f"{rid}_review.json", mime="application/json")
except ValueError as error:
    st.error(str(error))
