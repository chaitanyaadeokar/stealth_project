import json
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.core.config import Settings
from backend.app.core.system_log import SystemLogFormatter
from backend.app.pipelines.manager import PipelineManager
from backend.app.schemas.events import LiveEvent


def test_system_log_redacts_secrets_queries_and_raw_exception_messages():
    formatter = SystemLogFormatter(("key-secret",))
    access = logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1, "%s / %s %s %s %s",
        ("127.0.0.1", "GET", "/live?token=another-secret", "1.1", 200), None,
    )
    assert json.loads(formatter.format(access))["message"] == "GET /live HTTP/1.1 200"
    try:
        raise ValueError("private provider response")
    except ValueError:
        record = logging.LogRecord(
            "backend.test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
        record.details = {"text": "using key-secret", "saved": True}
    line = formatter.format(record)
    result = json.loads(line)
    assert result["details"] == {"text": "using [REDACTED]", "saved": True}
    assert result["error_type"] == "ValueError"
    assert "private provider response" not in line


@pytest.mark.asyncio
async def test_live_event_log_has_the_browser_output_and_utterance_id(caplog):
    manager = PipelineManager(Settings(_env_file=None), SimpleNamespace(save=AsyncMock()))
    subscriber = manager.subscribe(1)
    event = LiveEvent(
        type="reasoning", mic_id=1, text="Check the published audit.",
        source_event_id="source-turn", ethical_evaluation={"ethical_score": 82},
        decision_trail={"intent_classifier": {"intent": "fact_claim"}},
    )
    with caplog.at_level(logging.INFO):
        await manager.publish(event)
    assert subscriber.get_nowait() == event
    record = next(record for record in caplog.records if record.msg == "live_event_published")
    details = json.loads(SystemLogFormatter().format(record))["details"]
    assert details["utterance_id"] == event.source_event_id
    assert details["queued_subscribers"] == 1
    assert details["output"]["text"] == event.text
    assert details["output"]["ethical_evaluation"] == event.ethical_evaluation
    assert details["output"]["decision_trail"] == event.decision_trail
