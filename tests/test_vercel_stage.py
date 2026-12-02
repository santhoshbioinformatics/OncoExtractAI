"""Exercise the Vercel stage boundary without network access."""

import json
from pathlib import Path

import pytest

from deploy.vercel.prepare import stage_workspace


def test_stage_contains_only_public_web_assets_and_pinned_rewrites(tmp_path: Path) -> None:
    stage_workspace("https://API.example.com:443/", tmp_path)

    files = {
        item.relative_to(tmp_path).as_posix() for item in tmp_path.rglob("*") if item.is_file()
    }
    assert files == {
        "vercel.json",
        "public/index.html",
        "public/static/histology-banner.webp",
        "public/static/mark.svg",
        "public/static/workspace.css",
        "public/static/workspace.js",
    }
    config = json.loads((tmp_path / "vercel.json").read_text())
    assert config["outputDirectory"] == "public"
    assert {route["source"]: route["destination"] for route in config["rewrites"]} == {
        "/api/:path*": "https://api.example.com/api/:path*",
        "/health": "https://api.example.com/health",
        "/sign-in": "/index.html",
        "/register": "/index.html",
        "/workspace": "/index.html",
    }
    headers = {header["key"]: header["value"] for header in config["headers"][0]["headers"]}
    assert headers["Cache-Control"] == headers["Vercel-CDN-Cache-Control"] == "no-store"
    assert "connect-src 'self'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize(
    "origin",
    (
        "http://api.example.com",
        "https://localhost",
        "https://127.0.0.1",
        "https://api.local",
        "https://api.example.com/path",
        "https://api.example.com?next=https://different.example.com",
        "https://api.example.com#destination",
        "https://account:credential@api.example.com",  # pragma: allowlist secret
        "https://api.example.com\\@different.example.com",
    ),
)
def test_invalid_origins_are_rejected_before_writing(tmp_path: Path, origin: str) -> None:
    with pytest.raises(ValueError, match="public HTTPS origin"):
        stage_workspace(origin, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_stage_refuses_to_write_into_an_existing_project(tmp_path: Path) -> None:
    (tmp_path / "sentinel").write_text("existing file")
    with pytest.raises(ValueError, match="new or empty directory"):
        stage_workspace("https://api.example.com", tmp_path)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["sentinel"]
