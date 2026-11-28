"""Serve the React podcast frontend without changing page or API URLs."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from backend.app.pipelines.manager import PipelineManager

router = APIRouter()
FRONTEND_DIR = Path(__file__).resolve().parents[4] / "frontend" / "frontend_app"


def frontend_page() -> FileResponse:
    index = FRONTEND_DIR / "dist" / "index.html"
    if not index.is_file():
        raise HTTPException(
            status_code=503,
            detail="React frontend not built. Run: npm --prefix frontend/frontend_app ci && npm --prefix frontend/frontend_app run build",
        )
    return FileResponse(index, headers={"Cache-Control": "no-cache"})


@router.get("/api/live")
async def live_snapshot(request: Request) -> list[dict]:
    """Read the shared conversation even if a browser cannot open WebSockets."""
    manager: PipelineManager = request.app.state.pipeline_manager
    return [event.model_dump(mode="json") for event in manager.live_snapshot()]


@router.get("/", response_class=FileResponse)
async def microphone_selection() -> FileResponse:
    return frontend_page()


@router.get("/mic/{microphone_id}", response_class=FileResponse)
async def microphone_page(microphone_id: int) -> FileResponse:
    if microphone_id not in (1, 2):
        raise HTTPException(status_code=404, detail="Microphone not found")
    return frontend_page()


@router.get("/live", response_class=FileResponse)
async def live_page() -> FileResponse:
    return frontend_page()
