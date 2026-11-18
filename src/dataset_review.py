"""Persistent human review, separate from machine-generated preparation files."""
import copy
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ("histologic_diagnosis", "tumor_size", "pathological_t_category", "pathological_n_category")
STATUSES = ("pending", "supported", "not_documented", "cannot_be_assigned",
            "negated", "uncertain", "conflicting", "manual_review_required")


def new_review(draft):
    return {
        "report_id": draft["report_id"], "source_sha256": draft["source_sha256"],
        "revision": 0, "status": "in_progress", "eligible_for_training": False,
        "pages": [{"text": p["text"], "verified": False, "reviewer": ""} for p in draft["pages"]],
        "annotations": {name: {"value": "", "status": "pending", "quote": "",
                               "page": 1, "notes": ""} for name in FIELDS},
        "history": [],
    }


def save_review(path, state, expected_revision, reviewer, action):
    """Reject stale writes; atomically replace the local single-reviewer file."""
    if not reviewer.strip():
        raise ValueError("Enter your reviewer name.")
    path = Path(path)
    current = json.loads(path.read_text()) if path.exists() else {"revision": 0}
    if current["revision"] != expected_revision:
        raise ValueError("This report changed in another session. Reload before saving.")
    result = copy.deepcopy(state)
    result["revision"] = expected_revision + 1
    result["history"].append({"time": datetime.now(timezone.utc).isoformat(),
                              "reviewer": reviewer.strip(), "action": action,
                              "revision": result["revision"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(result, f, indent=2)
        temporary = f.name
    os.replace(temporary, path)
    return result


def update_page(state, index, text, verified, reviewer):
    result = copy.deepcopy(state)
    if text != result["pages"][index]["text"]:
        # Any text edit changes the reference text and may change later offsets.
        for annotation in result["annotations"].values():
            annotation["status"] = "pending"
        result["status"] = "in_progress"
        result.pop("evidence", None)
    result["pages"][index] = {"text": text, "verified": verified, "reviewer": reviewer}
    if not verified:
        result["status"] = "in_progress"
        result.pop("evidence", None)
    return result


def validate_completion(state):
    if not all(p["verified"] and p["reviewer"].strip() for p in state["pages"]):
        raise ValueError("Verify and save every page before completing the report.")
    offsets, offset = [], 0
    for page in state["pages"]:
        offsets.append(offset)
        offset += len(page["text"]) + 2
    evidence = {}
    for name in FIELDS:
        a = state["annotations"][name]
        status = a["status"]
        if status not in STATUSES or status in ("pending", "manual_review_required"):
            raise ValueError(f"{name}: resolve the field or leave the report in progress.")
        if status == "supported" and not a["value"].strip():
            raise ValueError(f"{name}: a supported field needs a value.")
        if status in ("not_documented", "negated", "conflicting") and a["value"].strip():
            raise ValueError(f"{name}: this status must not select a value.")
        if status != "not_documented" and not a["quote"].strip():
            raise ValueError(f"{name}: paste exact supporting text.")
        if status in ("conflicting", "uncertain") and not a["notes"].strip():
            raise ValueError(f"{name}: explain the conflict or uncertainty in notes.")
        evidence[name] = []
        if a["quote"]:
            if not 1 <= a["page"] <= len(state["pages"]):
                raise ValueError(f"{name}: invalid evidence page.")
            text = state["pages"][a["page"] - 1]["text"]
            if text.count(a["quote"]) != 1:
                raise ValueError(f"{name}: quote must match once on its page. Include more context.")
            start = offsets[a["page"] - 1] + text.index(a["quote"])
            evidence[name] = [{"text": a["quote"], "start_offset": start,
                               "end_offset": start + len(a["quote"]), "page": a["page"]}]
    return evidence
