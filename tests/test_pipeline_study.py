"""Phase 2 regression checks for held-out scoring and the human provenance gate."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from oncoextract.config import Settings
from oncoextract.evaluation.evaluation import values_match
from oncoextract.pipeline.study import StudyError, StudyStage, run_study
from oncoextract.review.dataset_review import FIELDS, new_review, validate_completion
from oncoextract.schemas import CORE_VARIABLES


def _write_json(path: Path, payload: Any) -> str:
    content = json.dumps(payload).encode("utf-8")
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


@pytest.fixture()
def approved_study(tmp_path: Path) -> tuple[Settings, Path, dict[str, Any]]:
    legacy = tmp_path / "original"
    legacy.mkdir()
    manifest = tmp_path / "approvals.json"
    settings = Settings(
        work_root=tmp_path / "work",
        legacy_review_dir=legacy,
        human_labels_manifest=manifest,
    )
    approvals = {"schema_version": 1, "reviews": []}
    for index, group in enumerate(("a", "b", "c", "c", "d")):
        report_id = f"fixture-{index}"
        quote = "pT2a" if index % 2 else "pT1a"
        source_text = f"Fixture {index}. Pathological T category: {quote}."
        state = new_review(
            {
                "report_id": report_id,
                "source_sha256": hashlib.sha256(report_id.encode()).hexdigest(),
                "pages": [{"text": source_text}],
            }
        )
        state["pages"][0].update(verified=True, reviewer="Fixture reviewer")
        for field in FIELDS:
            state["annotations"][field]["status"] = "not_documented"
        state["annotations"]["pathological_t_category"].update(
            status="supported", value=quote, quote=quote
        )
        state["evidence"] = validate_completion(state)
        state["status"] = "reviewed"
        state["revision"] = 1
        state["history"].append(
            {
                "time": "2026-01-01T00:00:00+00:00",
                "action": "Completed review",
                "reviewer": "Fixture reviewer",
                "revision": 1,
            }
        )
        digest = _write_json(legacy / f"{report_id}.json", state)
        approvals["reviews"].append(
            {
                "report_id": report_id,
                "case_id": group,
                "cohort": "LUAD",
                "review_sha256": digest,
                "human_attested": True,
            }
        )
    _write_json(manifest, approvals)
    return settings, manifest, approvals


def test_study_groups_cases_publishes_private_aggregates_and_reuses_artifacts(approved_study):
    settings, manifest, approvals = approved_study
    originals = {path: path.read_bytes() for path in settings.legacy_review_dir.glob("*.json")}
    events: list[tuple[int, int, str]] = []
    first = run_study(settings, "export", progress=lambda *event: events.append(event))
    assert first.cache_hits == 0
    assert first.train_reports + first.test_reports == 5
    assert first.train_reports >= 2 and first.test_reports >= 1
    assert events[-1] == (1, 1, "export: completed")

    files = {path.name: path.read_bytes() for path in first.directory.iterdir()}
    assert set(files) == {
        "run_manifest.json",
        "metrics.json",
        "metrics.csv",
        "confusion_matrix.csv",
        "report.md",
    }
    for content in files.values():
        assert b"Fixture reviewer" not in content
        assert b"fixture-0" not in content
        assert b"pT2a" not in content
    run = json.loads(files["run_manifest.json"])
    train_cases = {row["case_id_sha256"] for row in run["reports"]["train"]}
    test_cases = {row["case_id_sha256"] for row in run["reports"]["test"]}
    assert train_cases.isdisjoint(test_cases)
    assert len(train_cases | test_cases) == 4
    scores = json.loads(files["metrics.json"])
    assert scores["ground_truth"] == "human_attested"
    assert set(scores["models"]) == {"ml", "svm", "xgboost"}
    for fields in scores["models"].values():
        assert set(fields) == set(CORE_VARIABLES)
        for field in fields.values():
            assert field["reports"] == first.test_reports
            assert field["status_confusion"]
            assert {"precision", "recall", "f1_score"} <= field.keys()

    approvals["reviews"].reverse()
    _write_json(manifest, approvals)
    stages: tuple[tuple[StudyStage, int], ...] = (
        ("train", 3),
        ("compare", 3),
        ("evaluate", 1),
        ("export", 1),
    )
    original_times = {path: path.stat().st_mtime_ns for path in first.directory.iterdir()}
    for stage, hits in stages:
        repeat = run_study(settings, stage)
        assert repeat.run_id == first.run_id
        assert repeat.cache_hits == hits
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in original_times.items())
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_missing_manifest_cannot_fall_back_to_synthetic_fixtures(tmp_path: Path):
    settings = Settings(work_root=tmp_path / "work", human_labels_manifest=None)
    with pytest.raises(StudyError, match="approval manifest"):
        run_study(settings, "evaluate")
    assert not settings.work_root.exists()


@pytest.mark.parametrize("source", ["history", "pages"])
def test_ai_assisted_history_or_page_excludes_mixed_review(approved_study, source: str):
    settings, manifest, approvals = approved_study
    row = approvals["reviews"][0]
    path = settings.legacy_review_dir / f"{row['report_id']}.json"
    review = json.loads(path.read_bytes())
    if source == "history":
        review["history"].insert(
            0,
            {
                "time": "2026-01-01T00:00:00+00:00",
                "action": "Early draft",
                "reviewer": "  sAnDy (Ai-AssIsTeD) ",
                "revision": 0,
            },
        )
    else:
        review["pages"][0]["reviewer"] = "  sAnDy (Ai-AssIsTeD) "
    row["review_sha256"] = _write_json(path, review)
    _write_json(manifest, approvals)
    with pytest.raises(StudyError, match="AI-assisted or mixed"):
        run_study(settings, "train")
    assert not settings.work_root.exists()


def test_approval_requires_current_snapshot_and_affirmative_human_attestation(approved_study):
    settings, manifest, approvals = approved_study
    row = approvals["reviews"][0]
    row["human_attested"] = False
    _write_json(manifest, approvals)
    with pytest.raises(StudyError, match="affirmative human-only"):
        run_study(settings, "evaluate")
    row["human_attested"] = True
    row["review_sha256"] = "0" * 64
    _write_json(manifest, approvals)
    with pytest.raises(StudyError, match="missing or changed"):
        run_study(settings, "evaluate")
    assert not settings.work_root.exists()


def test_human_only_working_snapshot_does_not_hide_an_ai_assisted_legacy_page(approved_study):
    settings, manifest, _ = approved_study
    source = settings.legacy_review_dir / "fixture-0.json"
    original = source.read_bytes()
    settings.review_dir.mkdir(parents=True)
    (settings.review_dir / source.name).write_bytes(original)
    legacy = json.loads(original)
    legacy["pages"][0]["reviewer"] = "Sandy (AI-assisted)"
    _write_json(source, legacy)
    with pytest.raises(StudyError, match="AI-assisted or mixed"):
        run_study(settings, "evaluate", manifest_path=manifest)
    assert not settings.pipeline_cache_dir.exists()


def test_exact_numeric_measurements_are_not_compared_by_stripping_decimal_points():
    assert values_match("35 mm", "3.50 cm")
    assert not values_match("1.23 cm", "12.3 cm")
