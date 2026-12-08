"""FastAPI dependencies."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from backend.app.core.auth import DemoUser, read_token
from backend.app.core.config import Settings
from backend.app.core.errors import ForbiddenError, ModelNotLoadedError, NotAuthenticatedError
from backend.app.services.ctg_service import CTGService
from backend.app.services.heart_service import HeartService
from backend.app.services.maternal_service import MaternalService
from backend.app.services.model_service import ModelService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def require_model(request: Request) -> ModelService:
    """503 when the model failed to load at startup (missing or broken checkpoint)."""
    service: ModelService = request.app.state.model_service
    if not service.ready:
        raise ModelNotLoadedError(f"Model is not loaded. {service.load_error or ''}".strip())
    return service


def get_ctg_service(request: Request) -> CTGService:
    return request.app.state.ctg_service


def require_ctg(request: Request) -> CTGService:
    """503 when the CTG model failed to load at startup."""
    service: CTGService = request.app.state.ctg_service
    if not service.ready:
        raise ModelNotLoadedError(f"CTG model is not loaded. {service.load_error or ''}".strip())
    return service


def get_heart_service(request: Request) -> HeartService:
    return request.app.state.heart_service


def require_heart(request: Request) -> HeartService:
    """503 when the heart model failed to load at startup."""
    service: HeartService = request.app.state.heart_service
    if not service.ready:
        raise ModelNotLoadedError(f"Heart model is not loaded. {service.load_error or ''}".strip())
    return service


# ---------------------------------------------------------------- pregnancy tool (Brief 4, M6c)
def get_db(request: Request) -> Iterator[Session]:
    """One SQLAlchemy session per request, from the engine created at startup."""
    with request.app.state.sessionmaker() as s:
        yield s


def current_user(request: Request) -> DemoUser:
    """Demo bearer token (backend/app/core/auth.py). 401 without a valid token."""
    auth = request.headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise NotAuthenticatedError("Log in first (POST /api/v1/auth/demo-login) and send "
                                    "'Authorization: Bearer <token>'")
    return read_token(token.strip(), request.app.state.settings.demo_token_secret)


def require_doctor(user: Annotated[DemoUser, Depends(current_user)]) -> DemoUser:
    if user.role != "doctor":
        raise ForbiddenError("This needs the doctor role")
    return user


def get_maternal_service(request: Request) -> MaternalService:
    return request.app.state.maternal_service


def require_maternal(request: Request) -> MaternalService:
    """503 when the maternal model failed to load at startup."""
    service: MaternalService = request.app.state.maternal_service
    if not service.ready:
        raise ModelNotLoadedError(f"Maternal model is not loaded. {service.load_error or ''}".strip())
    return service
