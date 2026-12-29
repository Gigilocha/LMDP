"""Итоговый манифест шага: единственное, что читает оркестратор."""
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def git_commit() -> str | None:
    """Коммит, на котором запущен код. Пометка -dirty: есть незакоммиченные изменения."""
    root = Path(__file__).resolve().parents[2]
    try:
        run = lambda *args: subprocess.run(["git", *args], cwd=root, capture_output=True,
                                           text=True, check=True, timeout=30).stdout.strip()
        dirty = run("status", "--porcelain", "--untracked-files=no")
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


# читается при старте процесса: это тот код, который реально загружен
_COMMIT = git_commit()

# Каждый шаг это отдельный процесс, поэтому время считается от его запуска
_STARTED = time.monotonic()


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: Literal["data", "train", "eval"]
    stage: Literal["pt", "mid", "sft", "align", "rlvr"]
    status: Literal["completed", "failed"]
    config_hash: str = ""
    git_commit: str | None = None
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
    Manifest(config_hash=os.environ.get("LMDP_CONFIG_HASH", ""), git_commit=_COMMIT,
             duration_seconds=round(time.monotonic() - _STARTED, 1), **fields).save(path)
