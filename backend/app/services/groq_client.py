"""Groq chat completions with optional Groq and Hugging Face fallbacks."""

import asyncio
import logging
import math
import time
from types import SimpleNamespace

from openai import AsyncOpenAI, RateLimitError

from backend.app.core.system_log import log_output

logger = logging.getLogger(__name__)


class GroqClient:
    manages_rate_limits = True
    minimum_request_interval = 0.25
    retry_wait_budget = 3.0

    def __init__(self, settings):
        options = {
            "base_url": "https://api.groq.com/openai/v1",
            "timeout": settings.llm_timeout_sec,
            "max_retries": 0,
        }
        self._primary = AsyncOpenAI(api_key=settings.groq_api_key, **options)
        key = settings.groq_fallback_api_key
        self._fallback = (
            AsyncOpenAI(api_key=key, **options)
            if key and key != settings.groq_api_key
            else None
        )
        self._hugging_face = (
            AsyncOpenAI(
                api_key=settings.hf_token,
                base_url="https://router.huggingface.co/v1",
                timeout=settings.llm_timeout_sec,
                max_retries=0,
            )
            if settings.hf_token else None
        )
        self._hugging_face_model = settings.hf_fallback_model
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._request_lock = asyncio.Lock()
        self._next_request_at = 0.0
        self._cooldowns = {}

    async def _create(self, **request):
        clients = [("primary", self._primary)]
        if self._fallback is not None:
            clients.append(("fallback", self._fallback))
        if self._hugging_face is not None:
            clients.append(("hugging_face", self._hugging_face))
        deadline = time.monotonic() + self.retry_wait_budget
        for attempt in range(3):
            blocked = []
            for slot, client in clients:
                outgoing = request
                if slot == "hugging_face":
                    outgoing = {**request, "model": self._hugging_face_model}
                    if "max_completion_tokens" in outgoing:
                        outgoing["max_tokens"] = outgoing.pop("max_completion_tokens")
                key = (slot, outgoing.get("model"))
                async with self._request_lock:
                    cached = self._cooldowns.get(key)
                    if cached and cached[0] > time.monotonic():
                        blocked.append(cached)
                        continue
                    await asyncio.sleep(max(0.0, self._next_request_at - time.monotonic()))
                    self._next_request_at = time.monotonic() + self.minimum_request_interval
                    try:
                        response = await self._send(client, slot, outgoing)
                    except RateLimitError as error:
                        strikes = min((cached[1] if cached else 0) + 1, 3)
                        delay = 0.5 * 2 ** (strikes - 1)
                        subsecond = error.response.headers.get("retry-after-ms")
                        try:
                            hint = float(subsecond) / 1000 if subsecond else float(
                                error.response.headers.get("retry-after", "")
                            )
                            if math.isfinite(hint):
                                delay = max(delay, hint)
                        except ValueError:
                            pass
                        self._cooldowns[key] = (time.monotonic() + delay, strikes, error)
                        blocked.append(self._cooldowns[key])
                    else:
                        self._cooldowns.pop(key, None)
                        return response
            ready_at, _, error = min(blocked, key=lambda entry: entry[0])
            if attempt == 2 or ready_at > deadline or time.monotonic() >= deadline:
                raise error
            await asyncio.sleep(max(0.0, ready_at - time.monotonic()))

    async def _send(self, client, credential_slot, request):
        start = time.perf_counter()
        try:
            response = await client.chat.completions.create(**request)
        except Exception as error:
            log_output(
                logger, "groq_request_failed", model=request.get("model"),
                credential_slot=credential_slot, error_type=type(error).__name__,
                http_status=getattr(error, "status_code", None),
            )
            raise
        log_output(
            logger, "groq_request_completed", model=request.get("model"),
            credential_slot=credential_slot, response_id=getattr(response, "id", None),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        return response

    async def close(self):
        try:
            await self._primary.close()
        finally:
            try:
                if self._fallback is not None:
                    await self._fallback.close()
            finally:
                if self._hugging_face is not None:
                    await self._hugging_face.close()
