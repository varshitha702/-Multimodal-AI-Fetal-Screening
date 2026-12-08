"""FastAPI application factory.

Run from the repository root:
    uvicorn backend.app.main:app --reload --port 8000
OpenAPI docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import sessionmaker

from backend.app.api.v1.ctg_routes import router as ctg_router
from backend.app.api.v1.heart_routes import router as heart_router
from backend.app.api.v1.pregnancy_routes import router as pregnancy_router
from backend.app.api.v1.routes import router
from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.db.session import make_engine
from backend.app.schemas.prediction import DISCLAIMER
from backend.app.services.ctg_service import CTGService
from backend.app.services.heart_service import HeartService
from backend.app.services.maternal_service import MaternalService
from backend.app.services.model_service import ModelService

log = logging.getLogger("carmentaai.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model ONCE at startup; every request reuses it.
        service = ModelService(settings)
        service.load()
        app.state.model_service = service
        ctg = CTGService(settings)
        ctg.load()
        app.state.ctg_service = ctg
        heart = HeartService(settings)
        heart.load()
        app.state.heart_service = heart
        maternal = MaternalService(settings)
        maternal.load()
        app.state.maternal_service = maternal
        # Pregnancy timeline database (created on first start; demo data: python -m backend.app.db.seed)
        engine = make_engine(settings.database_url)
        app.state.sessionmaker = sessionmaker(engine, expire_on_commit=False)
        yield
        engine.dispose()
        log.info("shutdown")

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=("Fetal Heart & Health Screening. Ultrasound: automatic routing (heart / head / re-acquire), heart "
                     "and thorax segmentation with the cardiothoracic ratio, fetal head segmentation and HC, both with "
                     "uncertainty. CTG classification with SHAP, and a rule-based fetal health summary.\n\n"
                     f"**{DISCLAIMER}**"),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        log.info("request", extra={"request_id": request_id, "method": request.method,
                                   "path": request.url.path, "status": response.status_code,
                                   "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    register_exception_handlers(app)
    app.include_router(router)
    app.include_router(ctg_router)
    app.include_router(heart_router)
    app.include_router(pregnancy_router)
    return app


app = create_app()
