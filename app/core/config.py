"""Central, typed application settings.

Every tunable (database, secrets, which model backends to use, upload
limits) is read from environment variables - or a local `.env` file - in
exactly one place, so the rest of the code never calls `os.environ`
directly. This is the 12-factor "config in the environment" pattern: the
same container image runs on a laptop, in Docker Compose, or on Render
with nothing changed but env vars.
"""

from __future__ import annotations

import functools
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_INSECURE_DEFAULT_SECRET = "dev-secret-change-me"  # noqa: S105 - sentinel, rejected in production


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- runtime -----------------------------------------------------------
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"

    # --- persistence -------------------------------------------------------
    database_url: str = "sqlite:///./integrity_iq.db"
    auto_migrate: bool = True  # run `alembic upgrade head` on API startup

    # --- auth --------------------------------------------------------------
    jwt_secret_key: str = _INSECURE_DEFAULT_SECRET
    access_token_expire_minutes: int = 60 * 24
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- detection backends (see README "Deployment profiles") --------------
    # "auto" picks the best backend whose dependencies are installed.
    embedding_backend: Literal["auto", "minilm", "onnx", "lexical"] = "auto"
    ai_detector_backend: Literal["auto", "gpt2", "lite"] = "auto"
    granite_backend: Literal["auto", "watsonx", "local", "template"] = "auto"

    # --- IBM Granite -------------------------------------------------------
    watsonx_api_key: str = ""
    watsonx_project_id: str = ""
    watsonx_url: str = "https://us-south.ml.cloud.ibm.com"
    granite_model_id: str = "ibm/granite-3-8b-instruct"
    local_granite_model: str = "ibm-granite/granite-3.0-2b-instruct"

    # --- adaptive fusion -----------------------------------------------------
    min_labels_to_train: int = Field(default=25, ge=4)

    # --- upload limits -----------------------------------------------------
    max_upload_mb: int = 5
    min_submission_words: int = 40

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        # Allow a plain comma-separated env var: CORS_ORIGINS=https://a.com,https://b.com
        if isinstance(value, str) and not value.strip().startswith("["):
            return [v.strip() for v in value.split(",") if v.strip()]
        return value

    @field_validator("jwt_secret_key", "database_url", mode="before")
    @classmethod
    def _blank_means_default(cls, value: object, info) -> object:
        # `.env.example` ships these keys empty; an empty value must fall back to the
        # default (which production then rejects) instead of becoming an empty secret.
        if isinstance(value, str) and not value.strip():
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        # Render/Heroku hand out `postgres://...`; SQLAlchemy 2.x needs an
        # explicit driver, and we ship psycopg (v3).
        if value.startswith("postgres://"):
            value = value.replace("postgres://", "postgresql+psycopg://", 1)
        elif value.startswith("postgresql://"):
            value = value.replace("postgresql://", "postgresql+psycopg://", 1)
        return value

    @model_validator(mode="after")
    def _require_real_secret_in_production(self) -> Settings:
        if self.environment == "production" and (
            self.jwt_secret_key == _INSECURE_DEFAULT_SECRET or len(self.jwt_secret_key) < 32
        ):
            raise ValueError(
                "JWT_SECRET_KEY must be set to a random string of at least 32 characters when ENVIRONMENT=production."
            )
        return self

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def has_watsonx_credentials(self) -> bool:
        return bool(self.watsonx_api_key and self.watsonx_project_id)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
