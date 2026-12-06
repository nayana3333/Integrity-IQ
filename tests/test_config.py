import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_production_requires_a_real_jwt_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(environment="production")
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(environment="production", jwt_secret_key="too-short")
    assert Settings(environment="production", jwt_secret_key="x" * 40).environment == "production"


def test_render_style_postgres_urls_get_the_psycopg_driver():
    assert Settings(database_url="postgres://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"
    assert Settings(database_url="postgresql://u:p@h/db").database_url == "postgresql+psycopg://u:p@h/db"
    assert Settings(database_url="sqlite:///x.db").is_sqlite


def test_cors_origins_accept_comma_separated_env_values(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    assert Settings().cors_origins == ["https://a.example", "https://b.example"]


def test_watsonx_credentials_detection():
    assert not Settings().has_watsonx_credentials
    assert Settings(watsonx_api_key="k", watsonx_project_id="p").has_watsonx_credentials


def test_blank_values_from_env_example_fall_back_to_safe_defaults():
    assert Settings(jwt_secret_key="  ", database_url="").database_url.startswith("sqlite")
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(environment="production", jwt_secret_key="")


def test_env_example_parses_cleanly(tmp_path, monkeypatch):
    """Guards the shipped template: no inline comment may leak into a value."""
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    for key in ("ENVIRONMENT", "DATABASE_URL", "JWT_SECRET_KEY", "CORS_ORIGINS", "EMBEDDING_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text((Path(__file__).parent.parent / ".env.example").read_text())
    settings = Settings()
    assert settings.cors_origins == []
    assert settings.environment == "development"
    assert settings.embedding_backend == "auto"
    assert settings.jwt_secret_key == "dev-secret-change-me"
