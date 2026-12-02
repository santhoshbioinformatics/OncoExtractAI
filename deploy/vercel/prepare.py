"""Stage only the public frontend and its Vercel routing configuration."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

_STATIC = Path(__file__).resolve().parents[2] / "apps" / "web_app" / "static"
_ASSETS = {
    "index.html": "public/index.html",
    "histology-banner.webp": "public/static/histology-banner.webp",
    "mark.svg": "public/static/mark.svg",
    "workspace.css": "public/static/workspace.css",
    "workspace.js": "public/static/workspace.js",
}
_HEADER_POLICY = {
    "Cache-Control": "no-store",
    "CDN-Cache-Control": "no-store",
    "Vercel-CDN-Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
        "font-src 'self'; connect-src 'self'; manifest-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def _https_origin(value: str) -> str:
    message = "Use the Docker backend's public HTTPS origin, for example https://api.example.com."
    if any(ord(char) <= 32 or ord(char) >= 127 for char in value) or "?" in value or "#" in value:
        raise ValueError(message)
    try:
        url = urlsplit(value)
    except ValueError:
        raise ValueError(message) from None
    if (
        url.scheme != "https"
        or url.path not in {"", "/"}
        or not re.fullmatch(r"[a-z0-9.-]+(?::443)?", url.netloc, flags=re.IGNORECASE)
    ):
        raise ValueError(message)
    host = url.hostname or ""
    labels = host.split(".")
    if (
        len(host) > 253
        or len(labels) < 2
        or not labels[-1][0:1].isalpha()
        or labels[-1] in {"localhost", "local", "localdomain", "internal"}
        or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)
    ):
        raise ValueError(message)
    return f"https://{host}"


def stage_workspace(backend_origin: str, output_dir: Path) -> None:
    """Write the Vercel frontend to a directory reserved for deployment."""
    origin = _https_origin(backend_origin)
    if output_dir.is_symlink() or (
        output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir()))
    ):
        raise ValueError("The output must be a new or empty directory.")
    for name in _ASSETS:
        asset = _STATIC / name
        if asset.is_symlink() or not asset.is_file():
            raise ValueError(f"The expected frontend asset {name} is unavailable.")
    (output_dir / "public" / "static").mkdir(parents=True, exist_ok=False)
    for name, destination in _ASSETS.items():
        shutil.copyfile(_STATIC / name, output_dir / destination)

    config = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None,
        "buildCommand": None,
        "installCommand": None,
        "outputDirectory": "public",
        "headers": [
            {
                "source": "/:path*",
                "headers": [{"key": key, "value": value} for key, value in _HEADER_POLICY.items()],
            }
        ],
        "rewrites": [
            {"source": "/api/:path*", "destination": f"{origin}/api/:path*"},
            {"source": "/health", "destination": f"{origin}/health"},
            *[
                {"source": path, "destination": "/index.html"}
                for path in ("/sign-in", "/register", "/workspace")
            ],
        ],
    }
    with (output_dir / "vercel.json").open("x", encoding="utf-8") as config_file:
        config_file.write(json.dumps(config, indent=2) + "\n")


def main() -> None:
    """Validate command inputs and stage the deployment files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-origin", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        stage_workspace(args.backend_origin, args.output_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Vercel frontend staged in {args.output_dir}")


if __name__ == "__main__":
    main()
