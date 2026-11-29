"""Verify public pipeline commands against disposable fixture directories."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from oncoextract.cli import app
from oncoextract.config import Settings


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[CliRunner, Settings]]:
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path / "source",
        work_root=tmp_path / "work",
        audit_manifest=tmp_path / "audit.json",
        pdf_root=tmp_path / "source" / "pdf",
        draft_dir=tmp_path / "source" / "drafts",
        model_dir=tmp_path / "source" / "models",
        model_output_dir=tmp_path / "work" / "models",
        pipeline_cache_dir=tmp_path / "work" / "cache",
        human_labels_manifest=None,
    )
    monkeypatch.setattr("oncoextract.cli.get_settings", lambda: settings)
    root = logging.getLogger()
    old_handlers, old_level = root.handlers, root.level
    # The CLI manages its own handlers. Detach pytest's before invoking it.
    root.handlers = []
    try:
        yield CliRunner(), settings
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)


def test_ocr_summary_and_missing_extraction_model_are_machine_readable(cli) -> None:
    runner, settings = cli
    settings.pdf_root.mkdir(parents=True)
    source = settings.pdf_root / "synthetic.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Synthetic pipeline example")
        document.save(source)
    settings.audit_manifest.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "path": source.name,
                        "dataset": "LUAD",
                        "case": "synthetic",
                        "pages": [{"needs_ocr_review": False}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    ocr = runner.invoke(app, ["ocr"])
    assert ocr.exit_code == 0
    assert json.loads(ocr.stdout) == {
        "stage": "ocr",
        "processed": 1,
        "cached": 0,
        "failed": 0,
        "failures": {},
        "total": 1,
    }
    assert "pipeline_progress" in ocr.stderr
    for command in ("extract", "draft"):
        unavailable = runner.invoke(app, [command])
        assert unavailable.exit_code == 1
        assert json.loads(unavailable.stdout)["failures"] == {"model_unavailable": 1}
        assert "preparation_model_unavailable" in unavailable.stderr
        assert "Synthetic pipeline example" not in unavailable.stderr

    settings.audit_manifest.write_text("invalid synthetic manifest", encoding="utf-8")
    unreadable = runner.invoke(app, ["ocr"])
    assert unreadable.exit_code == 1
    event = json.loads(unreadable.stderr)
    assert event["event"] == "preparation_input_unavailable"
    assert "invalid synthetic manifest" not in unreadable.stderr


def test_attention_index_reports_unreadable_drafts_without_printing_paths(cli) -> None:
    runner, settings = cli
    invalid = settings.draft_dir / "LUAD" / "synthetic-invalid" / "draft.json"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("invalid JSON fixture", encoding="utf-8")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {"total": 1, "indexed": 0, "unreadable": 1}
    assert "synthetic-invalid" not in result.output


@pytest.mark.parametrize("command", ("train", "compare", "evaluate", "export"))
def test_study_commands_require_an_approval_manifest(cli, command: str) -> None:
    runner, settings = cli
    result = runner.invoke(app, [command])
    assert result.exit_code == 1
    assert json.loads(result.stderr)["event"] == "study_rejected"
    assert not settings.work_root.exists()
