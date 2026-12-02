"""Typed settings for read-only sources, working destinations, and product hosting."""

import re
from ipaddress import IPv6Address
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _checkout_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "src" / "oncoextract").is_dir():
        return candidate
    return Path.cwd()


def _from_workspace(data: dict[str, Any], *parts: str) -> Path:
    return Path(data["workspace_root"]).joinpath(*parts)


def _from_work_root(data: dict[str, Any], name: str) -> Path:
    return Path(data["work_root"]) / name


class Settings(BaseSettings):
    """Resolve ONCOEXTRACT_ environment overrides and checkout defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ONCOEXTRACT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        validate_default=True,
    )

    workspace_root: Path = Field(default_factory=_checkout_root)
    work_root: Path = Field(default_factory=lambda: Path.home() / ".local/share/oncoextract")
    pdf_root: Path = Field(default_factory=lambda data: _from_workspace(data, "Final dataset"))
    alternate_pdf_root: Path = Field(
        default_factory=lambda data: _from_workspace(data, "OncoExtractAI_Data")
    )
    audit_manifest: Path = Field(
        default_factory=lambda data: _from_workspace(
            data, "outputs", "dataset_audit", "pdf_audit.json"
        )
    )
    draft_dir: Path = Field(
        default_factory=lambda data: _from_workspace(data, "outputs", "dataset_preparation")
    )
    legacy_review_dir: Path = Field(
        default_factory=lambda data: _from_workspace(data, "outputs", "human_reviews")
    )
    model_dir: Path = Field(default_factory=lambda data: _from_workspace(data, "models"))
    demo_data_dir: Path = Field(default_factory=lambda data: _from_workspace(data, "data"))
    draft_output_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "drafts"))
    review_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "reviews"))
    adjudication_dir: Path = Field(
        default_factory=lambda data: _from_work_root(data, "adjudications")
    )
    model_output_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "models"))
    dataset_output_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "datasets"))
    pipeline_cache_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "cache"))
    evaluation_output_dir: Path = Field(
        default_factory=lambda data: _from_work_root(data, "evaluation")
    )
    product_state_dir: Path = Field(default_factory=lambda data: _from_work_root(data, "product"))
    product_db_path: Path = Field(
        default_factory=lambda data: Path(data["product_state_dir"]) / "product.sqlite3"
    )
    product_model_manifest: Path | None = None
    product_app_url: str = "http://127.0.0.1:8500"
    product_upload_policy: Literal["approved", "demo"] = "approved"
    product_webhook_port: int = Field(default=8502, ge=1024, le=65535)
    product_trial_runs: int = Field(default=10, ge=1)
    product_business_runs: int = Field(default=250, ge=1)
    product_enterprise_runs: int = Field(default=2000, ge=1)
    product_session_hours: int = Field(default=8, ge=1, le=168)
    product_trial_days: int = Field(default=14, ge=1, le=60)
    stripe_secret_key: SecretStr | None = None
    stripe_webhook_secret: SecretStr | None = None
    stripe_business_price_id: str | None = None
    stripe_enterprise_price_id: str | None = None
    human_labels_manifest: Path | None = None
    seed: int = 13
    test_fraction: float = Field(default=0.25, gt=0, lt=1)
    tesseract_command: str = "tesseract"
    ocr_language: str = "eng"
    ocr_page_segmentation: Literal[3, 4, 6, 11] = 3
    ocr_timeout_seconds: float = Field(default=120, gt=0)

    @field_validator(
        "workspace_root",
        "work_root",
        "pdf_root",
        "alternate_pdf_root",
        "audit_manifest",
        "draft_dir",
        "legacy_review_dir",
        "model_dir",
        "demo_data_dir",
        "draft_output_dir",
        "review_dir",
        "adjudication_dir",
        "model_output_dir",
        "dataset_output_dir",
        "pipeline_cache_dir",
        "evaluation_output_dir",
        "product_state_dir",
        "product_db_path",
        mode="after",
    )
    @classmethod
    def normalize_path(cls, value: Path) -> Path:
        """Expand the home directory and normalize relative settings."""
        return value.expanduser().resolve()

    @field_validator("human_labels_manifest", "product_model_manifest", mode="after")
    @classmethod
    def normalize_manifest(cls, value: Path | None) -> Path | None:
        """Normalize the optional operator-approved label manifest path."""
        return cls.normalize_path(value) if value is not None else None

    @field_validator("product_app_url")
    @classmethod
    def validate_product_url(cls, value: str) -> str:
        """Use an explicit HTTPS origin or plain HTTP on loopback."""
        error = "Use an HTTPS product origin or localhost HTTP, with no path, query, or fragment."
        if any(ord(character) < 33 or ord(character) > 126 for character in value):
            raise ValueError(error)
        parsed = urlsplit(value)
        host, port = parsed.hostname, parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or host is None
            or not re.fullmatch(
                r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?", parsed.netloc
            )
            or parsed.path not in {"", "/"}
            or "?" in value
            or "#" in value
            or port == 0
        ):
            raise ValueError(error)
        if ":" in host:
            host = f"[{IPv6Address(host).compressed}]"
        elif len(host) > 253 or any(
            not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ):
            raise ValueError(error)
        if parsed.scheme == "http" and host not in {"127.0.0.1", "localhost", "[::1]"}:
            raise ValueError(error)
        default_port = 443 if parsed.scheme == "https" else 80
        suffix = f":{port}" if port not in {None, default_port} else ""
        return f"{parsed.scheme}://{host}{suffix}"

    @field_validator("ocr_page_segmentation", mode="before")
    @classmethod
    def parse_ocr_page_segmentation(cls, value: object) -> object:
        """Convert an environment value to a supported numeric OCR mode."""
        return int(value) if isinstance(value, str) else value

    def resolve_pdf(self, reference: str | Path) -> Path:
        """Resolve a legacy PDF reference entirely within a configured source root."""
        path = Path(reference)
        if not path.is_absolute():
            prefix, *rest = path.parts or ("",)
            if prefix == "Final dataset":
                path = self.pdf_root.joinpath(*rest)
            elif prefix == "OncoExtractAI_Data":
                path = self.alternate_pdf_root.joinpath(*rest)
            else:
                path = self.pdf_root / path
        path = path.resolve()
        if path.suffix.lower() != ".pdf" or not any(
            path.is_relative_to(root) for root in (self.pdf_root, self.alternate_pdf_root)
        ):
            raise ValueError(
                "The PDF reference must point inside a configured PDF source directory."
            )
        return path

    def pdf_reference(self, source: str | Path) -> str:
        """Serialize a configured PDF source using its legacy path prefix."""
        path = self.resolve_pdf(source)
        if path.is_relative_to(self.pdf_root):
            return (Path("Final dataset") / path.relative_to(self.pdf_root)).as_posix()
        return (Path("OncoExtractAI_Data") / path.relative_to(self.alternate_pdf_root)).as_posix()

    def assert_unprotected(self, target: str | Path) -> Path:
        """Reject writes to the original checkout artifacts and configured input roots."""
        path = Path(target).expanduser().resolve()
        protected = (
            self.pdf_root,
            self.alternate_pdf_root,
            self.audit_manifest,
            self.draft_dir,
            self.legacy_review_dir,
            self.model_dir,
            self.demo_data_dir,
            *(
                self.workspace_root / name
                for name in ("data", "models", "outputs", "Final dataset", "OncoExtractAI_Data")
            ),
            *(
                _checkout_root() / name
                for name in ("data", "models", "outputs", "Final dataset", "OncoExtractAI_Data")
            ),
        )
        if path in {self.human_labels_manifest, self.product_model_manifest} or any(
            path.is_relative_to(root.resolve()) for root in protected
        ):
            raise ValueError("The destination is in a read-only data or model location.")
        return path

    def assert_write_path(self, target: str | Path, *, within: Path | None = None) -> Path:
        """Return a destination within the project's configured working directories."""
        path = self.assert_unprotected(target)
        working = (
            self.review_dir,
            self.adjudication_dir,
            self.draft_output_dir,
            self.model_output_dir,
            self.dataset_output_dir,
            self.pipeline_cache_dir,
            self.evaluation_output_dir,
            self.product_state_dir,
        )
        if not any(path.is_relative_to(root) for root in working):
            raise ValueError("The destination must be inside a configured working directory.")
        if within is not None and not path.is_relative_to(within.resolve()):
            raise ValueError(
                "The destination must be inside the working directory for this operation."
            )
        return path

    def review_destination(self, report_id: str) -> Path:
        """Return the writable JSON path for a report's review overlay."""
        if not report_id or report_id in {".", ".."} or any(char in report_id for char in "/\\\0"):
            raise ValueError("The report identifier is invalid.")
        target = self.review_dir / f"{report_id}.json"
        if target.is_symlink():
            raise ValueError("The writable review cannot be a symbolic link.")
        return self.assert_write_path(target, within=self.review_dir)


def get_settings() -> Settings:
    """Load settings from the current environment and optional local .env."""
    return Settings()
