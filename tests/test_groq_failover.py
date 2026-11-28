"""A denied optional provider must not hide a recoverable Groq rate limit."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from openai import PermissionDeniedError, AuthenticationError, RateLimitError

from backend.app.core.config import Settings
from backend.app.services.groq_client import GroqClient


def provider():
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())), close=AsyncMock())


def error(kind, status, retry_after=None):
    response = httpx.Response(status, request=httpx.Request('POST', 'https://example.invalid'),
                              headers={'retry-after': str(retry_after)} if retry_after else {})
    return kind('Synthetic provider failure', response=response, body=None)


def client_with(primary, fallback):
    settings = Settings(_env_file=None, groq_api_key='test-primary', groq_fallback_api_key=None, hf_token='test-hf')
    with patch('backend.app.services.groq_client.AsyncOpenAI', side_effect=[primary, fallback]):
        client = GroqClient(settings)
    client.minimum_request_interval = 0
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize('denied_type,status', [(PermissionDeniedError, 403), (AuthenticationError, 401)])
async def test_denied_hf_fallback_allows_primary_retry(denied_type, status):
    primary, hf = provider(), provider()
    expected = object()
    primary.chat.completions.create.side_effect = [error(RateLimitError, 429), expected]
    hf.chat.completions.create.side_effect = error(denied_type, status)
    client = client_with(primary, hf)
    try:
        assert await client.chat.completions.create(model='model', messages=[]) is expected
        assert primary.chat.completions.create.await_count == 2
        assert hf.chat.completions.create.await_count == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_long_groq_rate_limit_remains_rate_limit_not_fallback_auth_error():
    primary, hf = provider(), provider()
    limited = error(RateLimitError, 429, 45)
    primary.chat.completions.create.side_effect = limited
    hf.chat.completions.create.side_effect = error(PermissionDeniedError, 403)
    client = client_with(primary, hf)
    try:
        for _ in range(2):
            with pytest.raises(RateLimitError) as failure:
                await client.chat.completions.create(model='model', messages=[])
            assert failure.value is limited
        assert primary.chat.completions.create.await_count == 1
        assert hf.chat.completions.create.await_count == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_primary_auth_error_is_still_reported():
    primary, hf = provider(), provider()
    primary.chat.completions.create.side_effect = error(AuthenticationError, 401)
    client = client_with(primary, hf)
    try:
        with pytest.raises(AuthenticationError):
            await client.chat.completions.create(model='model', messages=[])
        hf.chat.completions.create.assert_not_awaited()
    finally:
        await client.close()
