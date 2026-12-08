"""Application settings, read from environment variables (prefix ``CARMENTAAI_``) or a ``.env`` file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CARMENTAAI_", env_file=".env", extra="ignore")

    app_name: str = "CarmentaAI API"
    version: str = "1.0.0"
    checkpoint_path: Path = REPO_ROOT / "outputs" / "hc18_unet_best.pth"
    # Standard-plane quality gate (FETAL_PLANES_DB classifier). If the file is missing the API still works and
    # every response says the plane check was unavailable.
    plane_checkpoint_path: Path = REPO_ROOT / "outputs" / "plane_classifier_best.pth"
    # CTG NSP classifier (XGBoost, committed); the CTG endpoints return 503 if it is missing.
    ctg_model_path: Path = REPO_ROOT / "outputs" / "ctg_xgb.json"
    # Fetal heart (FOCUS) two-channel U-Net; the heart endpoints return 503 if it is missing.
    heart_checkpoint_path: Path = REPO_ROOT / "outputs" / "heart_unet_best.pth"
    # Pregnancy timeline database (Brief 4, M6). SQLite file, gitignored; tests use a temporary file.
    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'carmentaai.db').as_posix()}"
    # Maternal risk model (M4); the maternal endpoint returns 503 if it is missing.
    maternal_model_path: Path = REPO_ROOT / "outputs" / "maternal_xgb.json"
    # Demo login (Brief 4, M6c): signs the role token. NOT real authentication; set your own value in .env.
    demo_token_secret: str = "carmentaai-demo-only-not-a-secret"
    demo_token_hours: float = 12.0
    # Recordings (CTG trace CSV, heartbeat CSV / WAV) may be larger than images.
    max_recording_mb: float = 50.0
    device: str | None = Field(default=None, description="'cuda', 'cpu' or None for automatic")
    max_upload_mb: float = 10.0
    min_image_side: int = 64
    max_image_pixels: int = 20_000_000
    allowed_content_types: tuple[str, ...] = ("image/png", "image/jpeg")
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def max_recording_bytes(self) -> int:
        return int(self.max_recording_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
