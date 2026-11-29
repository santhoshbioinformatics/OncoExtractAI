"""Content-addressed receipts for file-backed pipeline stages."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from oncoextract.config import Settings
from oncoextract.io.artifacts import stage_new_artifact

_RECEIPT_FORMAT = 1


class ReceiptError(ValueError):
    """A pipeline receipt is corrupt or inaccessible."""


def stage_key(*inputs: object) -> str:
    """Hash JSON-compatible stage inputs using their canonical representation."""
    encoded = json.dumps(
        inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return sha256(encoded.encode("utf-8")).hexdigest()


def _read_receipt[Output: BaseModel](path: Path, key: str, schema: type[Output]) -> Output:
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if (
            receipt["schema_version"] != _RECEIPT_FORMAT
            or receipt["key"] != key
            or receipt["output_sha256"] != stage_key(receipt["output"])
        ):
            raise ReceiptError("A cached stage receipt does not match its content.")
        return schema.model_validate(receipt["output"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ReceiptError(
            "A cached stage receipt could not be loaded. Choose a fresh cache directory."
        ) from error


def stage_artifact[Output: BaseModel](
    settings: Settings,
    stage: str,
    key: str,
    schema: type[Output],
    compute: Callable[[], Output],
) -> tuple[Output, bool]:
    """Load an existing receipt or publish a validated result once."""
    root = settings.pipeline_cache_dir
    path = settings.assert_write_path(root / stage / f"{key}.json", within=root)
    if path.exists():
        return _read_receipt(path, key, schema), True

    result = compute()
    output = result.model_dump(mode="json")
    receipt = {
        "schema_version": _RECEIPT_FORMAT,
        "key": key,
        "output_sha256": stage_key(output),
        "output": output,
    }
    try:
        with stage_new_artifact(path) as temporary, temporary.open("w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        # A concurrent run completed this stage first. Keep the durable winner.
        return _read_receipt(path, key, schema), True
    return result, False
