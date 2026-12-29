"""Запуск сгенерированного кода. Модель может написать что угодно, поэтому по умолчанию Docker."""
import subprocess
import sys
import tempfile

IMAGE = "python:3.12-slim"
MARKER = "__LMDP_TESTS_PASSED__"  # без метки sys.exit(0) внутри ответа засчитывался бы как успех


class RunnerUnavailable(RuntimeError):
    pass


def check_runner(runner: str) -> None:
    if runner == "local":
        return
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RunnerUnavailable(f"Docker не отвечает: {error}") from error
    if found.returncode != 0:
        raise RunnerUnavailable(f"Docker не запущен или нет образа. Выполни: docker pull {IMAGE}")


def passes(program: str, runner: str = "docker", timeout: int = 10) -> bool:
    program = f"{program}\nprint({MARKER!r})\n"
    if runner == "docker":
        # без сети, без записи на диск, с лимитами памяти и процессов
        command = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp",
                   "--memory", "512m", "--cpus", "1", "--pids-limit", "64", "--user", "65534",
                   IMAGE, "timeout", str(timeout), "python", "-"]
        limit = timeout + 60  # плюс запуск контейнера
    else:
        # НЕ изоляция: код выполняется прямо на машине
        command, limit = [sys.executable, "-I", "-"], timeout
    with tempfile.TemporaryDirectory() as folder:
        try:
            result = subprocess.run(command, input=program.encode("utf-8", "replace"),
                                    capture_output=True, timeout=limit, cwd=folder)
        except subprocess.TimeoutExpired:
            return False
    return result.returncode == 0 and MARKER.encode() in result.stdout
