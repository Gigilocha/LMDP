"""Итоговый манифест шага: единственное, что читает оркестратор."""
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# Каждый шаг это отдельный процесс, поэтому время считается от его запуска
_STARTED = time.monotonic()


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: Literal["data", "model", "train", "eval"]
    stage: Literal["pt", "mid", "sft", "align", "rlvr"]
    status: Literal["completed", "failed"]
    config_hash: str = ""
    finished_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_seconds: float | None = None
    inputs: dict[str, Path] = {}
    outputs: dict[str, Path] = {}
    metrics: dict[str, Any] = {}
    error: str | None = None

    @model_validator(mode="after")
    def check_error(self):
        # failed всегда с причиной, completed всегда без неё
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("error должен быть только у failed")
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def write_final_manifest(path: Path, **fields) -> None:
    fields = {k: v for k, v in fields.items() if v is not None}
    Manifest(config_hash=os.environ.get("LMDP_CONFIG_HASH", ""),
             duration_seconds=round(time.monotonic() - _STARTED, 1), **fields).save(path)
