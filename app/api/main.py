from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.db.migrate import upgrade_to_head

from . import routes_auth, routes_courses, routes_demo, routes_feedback, routes_submissions, routes_system
from .routes_system import VERSION

settings = get_settings()
logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s %(levelname)-7s %(name)s - %(message)s",
)
logger = logging.getLogger("integrity_iq")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.auto_migrate:
        upgrade_to_head()
        logger.info("Database is up to date")
    logger.info("IntegrityIQ API ready (environment=%s)", settings.environment)
    yield


app = FastAPI(
    title="IntegrityIQ",
    description=(
        "Adaptive, multi-signal academic-integrity API: semantic similarity, AI-text "
        "detection and stylometric drift, fused into one risk score that learns from "
        "instructor feedback and explained by an IBM Granite agent."
    ),
    version=VERSION,
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

for router in (
    routes_system.router,
    routes_auth.router,
    routes_courses.router,
    routes_submissions.router,
    routes_feedback.router,
    routes_demo.router,
):
    app.include_router(router)
