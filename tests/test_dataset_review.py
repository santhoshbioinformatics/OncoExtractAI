import pytest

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
