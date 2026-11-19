"""FastAPI application entry point for the HITL visualization and review workbench."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.benchmarks import router as benchmarksRouter
from app.api.clips import router as clipsRouter
from app.api.tactile import router as tactileRouter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

ALLOWED_ORIGINS_ENV_KEY = "ANNOTATION_CORS_ORIGINS"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data"


def createApp(artifactsRootDir: Path | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    application = FastAPI(
        title="Semantic and Visuo-Tactile Action Annotation Workbench API",
        version="0.2.0",
        description=(
            "9-stage visuo-tactile action annotation visualization, side-by-side multi-run comparison, "
            "HITL review, scene generalization analytics, and ego-atlas v0.3.0 export backend."
        ),
    )

    configuredOrigins = os.getenv(ALLOWED_ORIGINS_ENV_KEY, "http://localhost:5173")
    originList = [item.strip() for item in configuredOrigins.split(",") if item.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=originList,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "Authorization"],
    )

    staticRoot = (artifactsRootDir or DEFAULT_ARTIFACTS_DIR).resolve()
    staticRoot.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(staticRoot)), name="static")
    application.include_router(clipsRouter)
    application.include_router(benchmarksRouter)
    application.include_router(tactileRouter)

    @application.get("/api/health")
    def healthCheck() -> dict[str, str]:
        """Lightweight readiness probe."""
        return {"status": "ok", "mode": "visualization_and_hitl_review"}

    return application


app = createApp()
