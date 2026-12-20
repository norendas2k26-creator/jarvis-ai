"""Configuration management for JARVIS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    jarvis_model: str = Field(default="gemini-3.5-flash-lite", alias="JARVIS_MODEL")
    jarvis_fallback_models: str = Field(
        default="gemini-3.6-flash,gemini-3.8-flash,gemini-4-hydrogen",
        alias="JARVIS_FALLBACK_MODELS",
    )
    jarvis_transcribe_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="JARVIS_TRANSCRIBE_MODEL",
    )
    jarvis_transcribe_fallback_models: str = Field(
        default="gemini-3.6-flash",
        alias="JARVIS_TRANSCRIBE_FALLBACK_MODELS",
    )
    jarvis_alt_llm_base_url: str = Field(default="", alias="JARVIS_ALT_LLM_BASE_URL")
    jarvis_alt_llm_api_key: str = Field(default="", alias="JARVIS_ALT_LLM_API_KEY")
    jarvis_alt_llm_model: str = Field(
        default="openai/gpt-oss-120b",
        alias="JARVIS_ALT_LLM_MODEL",
    )
    jarvis_llm_provider: Literal["auto", "gemini", "alt"] = Field(
        default="auto",
        alias="JARVIS_LLM_PROVIDER",
    )
    jarvis_live_model: str = Field(
        default="gemini-4-live",
        alias="JARVIS_LIVE_MODEL",
    )
    jarvis_thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] = Field(
        default="low",
        alias="JARVIS_THINKING_LEVEL",
    )
    jarvis_embedding_model: str = Field(
        default="gemini-embedding-001",
        alias="JARVIS_EMBEDDING_MODEL",
    )
    jarvis_wake_word: str = Field(default="jarvis", alias="JARVIS_WAKE_WORD")
    jarvis_host: str = Field(default="127.0.0.1", alias="JARVIS_HOST")
    jarvis_port: int = Field(default=8000, alias="JARVIS_PORT")
    jarvis_safety_mode: Literal["ask", "safe_only", "auto"] = Field(
        default="ask",
        alias="JARVIS_SAFETY_MODE",
    )
    jarvis_data_dir: Path = Field(default=Path("data"), alias="JARVIS_DATA_DIR")
    jarvis_workspace_root: Path = Field(
        default_factory=lambda: Path.cwd(),
        alias="JARVIS_WORKSPACE_ROOT",
    )
    jarvis_allow_outside_workspace: bool = Field(
        default=False,
        alias="JARVIS_ALLOW_OUTSIDE_WORKSPACE",
    )
    jarvis_api_token: str = Field(default="", alias="JARVIS_API_TOKEN")
    jarvis_cors_origins: str = Field(default="", alias="JARVIS_CORS_ORIGINS")
    jarvis_max_tool_rounds: int = Field(default=8, alias="JARVIS_MAX_TOOL_ROUNDS")

    @property
    def db_path(self) -> Path:
        return self.jarvis_data_dir / "jarvis.db"

    @property
    def screenshots_dir(self) -> Path:
        return self.jarvis_data_dir / "screenshots"

    def ensure_dirs(self) -> None:
        self.jarvis_data_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Load settings and ensure required data directories exist."""
    settings = Settings()
    if os.environ.get("VERCEL") and settings.jarvis_data_dir == Path("data"):
        settings.jarvis_data_dir = Path("/tmp/jarvis-data")
    settings.ensure_dirs()
    return settings
