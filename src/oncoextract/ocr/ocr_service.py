"""Local-only Tesseract OCR service for rendered PDF pages."""

from __future__ import annotations

import re
import subprocess
from functools import cached_property
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from shutil import which

from PIL import Image

from oncoextract.config import get_settings


class OCRServiceError(RuntimeError):
    """Raised when local OCR cannot be completed."""


class OCRService:
    """Run Tesseract locally; page image bytes are never persisted."""

    def __init__(
        self,
        *,
        tesseract_command: str | None = None,
        timeout: float | None = None,
    ) -> None:
        if tesseract_command is None or timeout is None:
            settings = get_settings()
            tesseract_command = (
                settings.tesseract_command if tesseract_command is None else tesseract_command
            )
            timeout = settings.ocr_timeout_seconds if timeout is None else timeout
        self.command = tesseract_command
        self.timeout = timeout

    def _run(self, *arguments: str, payload: bytes | None = None) -> str:
        try:
            result = subprocess.run(
                [self.command, *arguments],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise OCRServiceError("Local Tesseract could not complete the request.") from error
        return result.stdout.decode("utf-8", errors="replace")

    @cached_property
    def _installed_languages(self) -> tuple[Path | None, list[str]]:
        lines = self._run("--list-langs").strip().splitlines()
        if not lines:
            raise OCRServiceError("Local Tesseract returned no language information.")
        header, *languages = lines
        directory = re.search(r'"([^"]+)"', header)
        languages = sorted(item.strip() for item in languages if item.strip())
        return Path(directory[1]) if directory else None, languages

    @staticmethod
    def available_languages() -> list[str]:
        """List the languages available to the configured local Tesseract."""
        try:
            return OCRService()._installed_languages[1] or ["eng"]
        except (OCRServiceError, ValueError):
            return ["eng"]

    def fingerprint(self, language: str) -> str:
        """Identify the OCR executable version and active language weights."""
        directory, languages = self._installed_languages
        if language not in languages or directory is None:
            raise OCRServiceError("The configured Tesseract language is unavailable.")
        executable = which(self.command)
        if executable is None:
            raise OCRServiceError("The configured Tesseract executable is unavailable.")
        try:
            with Path(executable).open("rb") as binary:
                executable_digest = file_digest(binary, "sha256").digest()
            with (directory / f"{language}.traineddata").open("rb") as language_file:
                language_digest = file_digest(language_file, "sha256").digest()
        except OSError as error:
            raise OCRServiceError("The configured Tesseract files could not be read.") from error
        version = self._run("--version")
        return sha256(version.encode("utf-8") + executable_digest + language_digest).hexdigest()

    def extract_text(
        self,
        image_bytes: bytes,
        *,
        language: str = "eng",
        page_segmentation: int = 6,
        auto_orient: bool = False,
    ) -> str:
        """Transcribe a rendered page using local Tesseract."""
        if not image_bytes:
            raise OCRServiceError("The rendered page image is empty.")
        if page_segmentation not in {3, 4, 6, 11}:
            raise OCRServiceError("Unsupported OCR page segmentation mode.")
        try:
            _, languages = self._installed_languages
            if language not in languages:
                raise OCRServiceError(f"Tesseract language {language!r} is not installed.")
            with Image.open(BytesIO(image_bytes)) as source:
                image = source.convert("RGB")
                if auto_orient:
                    try:
                        osd = self._run(
                            "stdin", "stdout", "-l", "osd", "--psm", "0", payload=_png(image)
                        )
                        match = re.search(r"Rotate:\s*(\d+)", osd)
                        rotation = int(match.group(1)) if match else 0
                        if rotation:
                            image = image.rotate(-rotation, expand=True, fillcolor="white")
                    except OCRServiceError:
                        pass
                return self._run(
                    "stdin",
                    "stdout",
                    "-l",
                    language,
                    "--psm",
                    str(page_segmentation),
                    payload=_png(image),
                ).strip()
        except (OSError, ValueError) as error:
            raise OCRServiceError("Local OCR could not read the rendered page.") from error


def _png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", dpi=image.info.get("dpi", (300, 300)))
    return buffer.getvalue()
