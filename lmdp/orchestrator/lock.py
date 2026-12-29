"""Один оркестратор на одну папку dump: второй запуск стёр бы данные первого."""
import os
from contextlib import contextmanager
from pathlib import Path

import psutil


@contextmanager
def run_lock(dump: Path):
    path = dump.with_name(dump.name + ".lock")  # рядом, а не внутри: dump очищается
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            owner = path.read_text().strip()
            if owner.isdigit() and psutil.pid_exists(int(owner)):
                raise RuntimeError(f"Уже идёт запуск (процесс {owner}). Блокировка: {path}")
            path.unlink(missing_ok=True)  # остался от упавшего запуска
    with os.fdopen(handle, "w") as file:
        file.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
