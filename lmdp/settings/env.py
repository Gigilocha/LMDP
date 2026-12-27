"""Машинные настройки из .env: то, что зависит от компьютера, а не от эксперимента."""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    dump: Path | None = None
    cache: Path | None = None
    device: str = "auto"
    hf_token: str | None = Field(None, validation_alias=AliasChoices("HF_TOKEN", "HF"))
    fasttext_lang_model: Path | None = None


@lru_cache
def get_env_settings() -> EnvSettings:
    return EnvSettings()
