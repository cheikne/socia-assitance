import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.ai_services.router import router as ai_services_router
from app.analytics.router import router as analytics_router
from app.auth.router import router as auth_router
from app.conversations.router import router as conversations_router
from app.core.config import get_settings
from app.media.router import router as media_router
from app.meta_integration.router import router as meta_integration_router
from app.notifications.router import router as notifications_router
from app.scheduler.router import router as scheduler_router
from app.tasks.router import router as tasks_router
from app.users.router import router as users_router
from app.voice.router import router as voice_router
from app.voice_agent.router import router as voice_agent_router

settings = get_settings()

# Without this, app loggers (tool calls, failed publishes, Claude errors)
# fall back to Python's WARNING-only default and info lines never reach
# `docker compose logs backend`.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # its URLs can carry access tokens

app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.environment == "development" else [settings.frontend_origin],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
    auth_router,
    users_router,
    ai_services_router,
    conversations_router,
    voice_router,
    meta_integration_router,
    scheduler_router,
    analytics_router,
    tasks_router,
    notifications_router,
    media_router,
    voice_agent_router,
):
    app.include_router(router, prefix="/api")

# Draft media, served by filename (see app/media/router.py's `_asset_url`)
# so Meta's Graph API can fetch it by absolute URL when publishing (Phase
# 4) — deliberately outside `/api` since it's raw file bytes, not JSON.
Path(settings.media_storage_dir).mkdir(parents=True, exist_ok=True)
app.mount(
    "/media-files", StaticFiles(directory=settings.media_storage_dir), name="media-files"
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
