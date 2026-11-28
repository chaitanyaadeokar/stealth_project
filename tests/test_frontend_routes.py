"""React hosting must preserve routes and avoid swallowing API or asset errors."""

import re
from pathlib import Path

import httpx
import pytest

from backend.app.api.routes import pages
from backend.app.main import create_app


@pytest.mark.asyncio
async def test_react_pages_assets_and_worklet(monkeypatch):
    # No lifespan: this check must not start models, database connections or servers.
    app = create_app()
    monkeypatch.chdir(Path(__file__).parent)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        index = await client.get("/")
        assert index.status_code == 200
        assert '<div id="root"></div>' in index.text
        assert index.headers["cache-control"] == "no-cache"
        for path in ("/mic/1", "/mic/2", "/live"):
            response = await client.get(path)
            assert response.status_code == 200
            assert response.content == index.content
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index.text)
        assert len(assets) >= 2
        for path in assets:
            response = await client.get(path)
            assert response.status_code == 200
            assert response.content
        worklet = await client.get("/static/js/pcm-capture.js")
        assert worklet.status_code == 200
        assert "registerProcessor" in worklet.text
        for path in ("/mic/3", "/api/not-a-route", "/assets/missing.js"):
            assert (await client.get(path)).status_code == 404


@pytest.mark.asyncio
async def test_missing_build_reports_actionable_error(monkeypatch, tmp_path):
    app = create_app()
    monkeypatch.setattr(pages, "FRONTEND_DIR", tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/")
        assert response.status_code == 503
        assert "run build" in response.json()["detail"]
