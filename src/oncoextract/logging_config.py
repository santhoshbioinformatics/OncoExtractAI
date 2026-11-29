"""Structured console logging for the script entry points."""

import json
import logging
from datetime import UTC, datetime

_BASE_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)


class JsonFormatter(logging.Formatter):
    """Encode an event and explicitly supplied structured fields as JSON."""

    def format(self, record: logging.LogRecord) -> str:
        """Return a JSON event without formatting exception payloads."""
        fields = {
            key: value
            for key, value in vars(record).items()
            if key not in _BASE_FIELDS and key not in {"asctime", "message"}
        }
        return json.dumps(
            {
                **fields,
                "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "event": record.getMessage(),
            }
        )


def configure_logging(level: int = logging.INFO) -> None:
    """Install the application console handler for a standalone CLI."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
