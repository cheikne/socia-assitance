from fastapi import APIRouter

from app.tasks import models  # noqa: F401

router = APIRouter(prefix="/tasks", tags=["tasks"])
