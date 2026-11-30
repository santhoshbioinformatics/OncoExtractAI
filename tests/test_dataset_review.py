from copy import deepcopy

import pytest

from oncoextract.review.dataset_review import completion_issues
from src.dataset_review import new_review, save_review, update_page, validate_completion


def sample():
    return new_review({"report_id": "case", "source_sha256": "hash",
                       "pages": [{"text": "diagnosis pT1"}]})


def completed():
    state = sample()
    state["pages"][0].update(verified=True, reviewer="Reviewer")
    for a in state["annotations"].values():
        a.update(status="not_documented")
    state["annotations"]["pathological_t_category"].update(
        status="supported", value="pT1", quote="pT1")
    return state


def test_unreviewed_pages_block_completion():
    with pytest.raises(ValueError, match="every page"):
        validate_completion(sample())


def test_exact_quote_and_offsets():
    state = completed()
    span = validate_completion(state)["pathological_t_category"][0]
    assert state["pages"][0]["text"][span["start_offset"]:span["end_offset"]] == "pT1"
    state["annotations"]["pathological_t_category"]["quote"] = "pT2"
    with pytest.raises(ValueError, match="match once"):
        validate_completion(state)


def test_text_edits_invalidate_decisions():
    state = completed()
    state["status"] = "reviewed"
    state["evidence"] = validate_completion(state)
    updated = update_page(state, 0, "corrected pT2", True, "Reviewer")
    assert updated["status"] == "in_progress"
    assert "evidence" not in updated
    assert all(a["status"] == "pending" for a in updated["annotations"].values())
    assert state["pages"][0]["text"] == "diagnosis pT1"


def test_save_requires_identity_and_rejects_stale_revision(tmp_path):
    target = tmp_path / "review.json"
    with pytest.raises(ValueError, match="name"):
        save_review(target, sample(), 0, "", "save")
    result = save_review(target, sample(), 0, "Reviewer", "save")
    assert result["revision"] == 1 and result["history"][0]["reviewer"] == "Reviewer"
    with pytest.raises(ValueError, match="another session"):
        save_review(target, sample(), 0, "Reviewer", "save")


def test_unresolved_or_inconsistent_fields_block_completion():
    state = completed()
    state["annotations"]["tumor_size"]["status"] = "manual_review_required"
    with pytest.raises(ValueError, match="resolve"):
        validate_completion(state)
    state["annotations"]["tumor_size"].update(status="not_documented", value="2 cm")
    with pytest.raises(ValueError, match="must not select"):
        validate_completion(state)


def test_inline_completion_issues_apply_the_same_quote_rules_as_finalizing():
    state = completed()
    state["pages"][0].update(text="diagnosis pT1 and pT1", reviewer=" ")
    annotations = state["annotations"]
    annotations["histologic_diagnosis"].update(status="supported", value="")
    annotations["tumor_size"].update(status="conflicting", value="", quote="diagnosis", notes="")
    annotations["pathological_n_category"].update(
        status="cannot_be_assigned", quote="diagnosis", page=2
    )
    original = deepcopy(state)

    issues = completion_issues(state)
    assert "every page" in issues["pages"]
    assert "needs a value" in issues["histologic_diagnosis"]
    assert "uncertainty in notes" in issues["tumor_size"]
    assert "match once" in issues["pathological_t_category"]
    assert "evidence page" in issues["pathological_n_category"]
    with pytest.raises(ValueError, match="every page"):
        validate_completion(state)
    assert state == original


def test_evidence_coordinates_include_the_confirmed_page_separator_and_unicode():
    state = completed()
    state["pages"][0]["text"] = "Page one: gross description, 3 × 2 cm."
    second_page = "Page two: β-catenin reviewed. Stage pT1."
    state["pages"].append({"text": second_page, "reviewer": "Reviewer", "verified": True})
    state["annotations"]["pathological_t_category"]["page"] = 2
    (evidence,) = validate_completion(state)["pathological_t_category"]
    joined = "\n\n".join(page["text"] for page in state["pages"])
    assert evidence["start_offset"] == len(state["pages"][0]["text"]) + 2 + second_page.index("pT1")
    assert joined[evidence["start_offset"]:evidence["end_offset"]] == evidence["text"] == "pT1"
    assert evidence["page"] == 2
