from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.db import engine
from app.services.runtime import get_runtime

from .schemas import SystemStatus

router = APIRouter(tags=["system"])

VERSION = "1.0.0"


@router.get("/health")
def health():
    """Liveness + database reachability. Cheap on purpose: never loads a model."""
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"status": "ok"}


@router.get("/system/status", response_model=SystemStatus)
def system_status():
    """Which detection backends are active (builds them on first call)."""
    info = get_runtime().describe()
    return SystemStatus(
        status="ok",
        version=VERSION,
        embedder=str(info["embedder"]),
        ai_detector=str(info["ai_detector"]),
        ai_calibrated=bool(info["ai_calibrated"]),
        report_engine=str(info["report_engine"]),
    )
