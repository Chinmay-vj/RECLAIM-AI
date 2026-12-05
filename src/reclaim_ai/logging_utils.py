"""UTC structured logging with console and rotating-file handlers."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from .config import ProjectConfig, ensure_runtime_directories

_STANDARD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__) | {
    "message",
    "asctime",
}


class JsonFormatter(logging.Formatter):
    """Format each record as one structured JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, timezone.utc)
        data: dict[str, object] = {
            "timestamp": timestamp.isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        data.update(
            {
                key: value
                for key, value in record.__dict__.items()
                if key not in _STANDARD_FIELDS and not key.startswith("_")
            }
        )
        return json.dumps(data, ensure_ascii=True, default=str)


def configure_logging(
    config: ProjectConfig,
    *,
    logger_name: str = "reclaim_ai",
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure idempotent console and rotating-file JSON logging."""
    ensure_runtime_directories(config)
    logger = logging.getLogger(logger_name)
    logger.setLevel(config.log_level)
    logger.propagate = False

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    formatter = JsonFormatter()
    console = logging.StreamHandler(stream or sys.stdout)
    console.setFormatter(formatter)
    file_handler = RotatingFileHandler(
        Path(config.logs_dir) / "reclaim_ai.log",
        maxBytes=config.log_max_bytes,
        backupCount=config.log_backup_count,
        encoding="utf-8",
        delay=False,
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def flush_logger(logger: logging.Logger) -> None:
    """Flush every attached handler so progress is visible and persisted now."""
    for handler in logger.handlers:
        handler.flush()
