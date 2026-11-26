"""Write structured first-party runtime logs to the project log file."""

import json
import logging
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[3] / "system.log"


class SystemLogFormatter(logging.Formatter):
    def __init__(self, secrets=()):
        super().__init__()
        self._secrets = sorted({value for value in secrets if value}, key=len, reverse=True)

    def format(self, record):
        if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
            _, method, target, version, status = record.args
            message = f"{method} {target.split('?', 1)[0]} HTTP/{version} {status}"
        else:
            message = record.getMessage()
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "message": message,
        }
        if hasattr(record, "details"):
            entry["details"] = record.details
        if record.exc_info and record.exc_info[0] is not None:
            # Exception messages can contain provider bodies or database parameters.
            entry["error_type"] = record.exc_info[0].__name__
            frames = traceback.extract_tb(record.exc_info[2])
            entry["stack"] = [f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}" for frame in frames]

        return json.dumps(self._redact(entry), ensure_ascii=False, default=str)

    def _redact(self, value):
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[REDACTED]")
            return value
        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]
        return value


def configure_system_log(settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    backend = logging.getLogger("backend")
    backend.setLevel(level)
    handler = next(
        (item for item in backend.handlers if getattr(item, "_panel_system_log", False)),
        None,
    )
    if handler is None:
        handler = RotatingFileHandler(LOG_PATH, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler._panel_system_log = True
        backend.addHandler(handler)
    handler.setLevel(level)
    handler.setFormatter(SystemLogFormatter(
        (settings.groq_api_key, settings.groq_fallback_api_key, settings.hf_token, settings.database_url)
    ))

    # Uvicorn configures its own console handlers and normally disables propagation.
    server = logging.getLogger("uvicorn")
    server.addHandler(handler)
    access = logging.getLogger("uvicorn.access")
    if not access.propagate:
        access.addHandler(handler)
    else:
        access.removeHandler(handler)


def log_output(logger, stage, **details):
    """Record a correlated stage result without logging request credentials."""
    if logger.isEnabledFor(logging.INFO):
        logger.info(stage, extra={"details": details})
