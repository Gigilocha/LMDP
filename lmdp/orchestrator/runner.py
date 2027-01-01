"""Жизненный цикл запуска: стадии -> проекты -> проверка итоговых манифестов."""
import hashlib
import os
import shutil
import subprocess
import sys

import yaml

from lmdp.monitoring.manifest import Manifest
from lmdp.orchestrator.lock import run_lock
from lmdp.settings.load import config_files
from lmdp.settings.paths import ALL_STAGES as STAGES, ExperimentPaths, experiment_name

# шаг -> модуль, который запускается отдельным процессом
PROJECTS = {
    "data": "scripts.data.run_data",
    "train": "scripts.train.run_train",
    "eval": "scripts.eval.run_eval",
}


def config_hash(paths: ExperimentPaths, project: str, stage: str) -> str:
    digest = hashlib.sha256()
    for name in config_files(project, stage):
        digest.update(name.encode())
        digest.update((paths.configs / name).read_bytes())
    return digest.hexdigest()


def read_manifest(path) -> Manifest | None:
    try:
        return Manifest.load(path)
    except (OSError, ValueError):  # ValidationError наследует ValueError
        return None


def is_done(manifest: Manifest | None, project: str, stage: str, expected_hash: str) -> bool:
    return bool(
        manifest
        and manifest.status == "completed"
        and manifest.project == project
        and manifest.stage == stage
        and manifest.config_hash == expected_hash
        and all(path.exists() for path in manifest.outputs.values())
    )


def prepare_dump(paths: ExperimentPaths, run_name: str, resume: bool) -> None:
    """Новый запуск начинает с пустого dump; продолжить можно только свой."""
    owner = paths.dump / ".owner"
    key = f"{experiment_name(paths.experiment)}/{run_name}"
    if resume:
        if not owner.exists() or owner.read_text(encoding="utf-8") != key:
            raise RuntimeError(f"В dump лежат данные другого запуска, продолжить {key} нельзя")
        return
    # DUMP задаётся в .env: чужую непустую папку не удаляем
    foreign = paths.dump.exists() and any(item.name != "keep" for item in paths.dump.iterdir())
    if foreign and not owner.exists():
        raise RuntimeError(f"{paths.dump} не пустая и создана не оркестратором, удалять не буду")
    paths.dump.mkdir(parents=True, exist_ok=True)
    for item in paths.dump.iterdir():
        if item.name != "keep":  # keep переживает новые запуски
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    owner.write_text(key, encoding="utf-8")


def run(paths: ExperimentPaths, number: int, logger, resume: bool = False, only_stage: str | None = None) -> bool:
    with run_lock(paths.dump):
        return _run(paths, number, logger, resume, only_stage)


def _run(paths: ExperimentPaths, number: int, logger, resume: bool, only_stage: str | None) -> bool:
    stages = yaml.safe_load((paths.configs / "orchestrator.yaml").read_text(encoding="utf-8"))["stages"]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"Неизвестные стадии в orchestrator.yaml: {unknown}")

    run_dir = paths.run_dir(number)
    prepare_dump(paths, run_dir.name, resume)
    run_dir.mkdir(parents=True, exist_ok=True)
    # копия конфигов: по манифестам видно только хеш
    shutil.copytree(paths.configs, run_dir / "configs", dirs_exist_ok=True)

    previous, dirty = None, False
    for stage in stages:
        if only_stage and stage != only_stage:
            previous = stage
            continue
        for project in PROJECTS:
            expected = config_hash(paths, project, stage)
            manifest_path = run_dir / "manifests" / stage / f"{project}.json"
            # после перезапуска любого шага все следующие тоже перезапускаются
            if not dirty and is_done(read_manifest(manifest_path), project, stage, expected):
                logger.info("%s/%s: уже выполнен, пропуск", stage, project)
                continue
            # eval ничего не передаёт дальше: его повтор не должен переобучать следующие стадии
            dirty = dirty or project != "eval"
            if project == "train":  # модель будет новой, старые результаты сравнения к ней не относятся
                (run_dir / "manifests" / "comparison" / f"{stage}.json").unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)

            env = os.environ | {
                "LMDP_CONFIG_DIR": str(paths.configs),
                "LMDP_RUN_DIR": str(run_dir),
                "LMDP_DUMP_DIR": str(paths.dump),
                "LMDP_CACHE_DIR": str(paths.cache),
                "LMDP_CONFIG_HASH": expected,
                "LMDP_PREV_STAGE": previous or "",
                "PYTHONUTF8": "1",
                "HF_HOME": str(paths.cache / "huggingface"),
            }
            logger.info("%s/%s: запуск", stage, project)
            code = subprocess.run(
                [sys.executable, "-m", PROJECTS[project], "--stage", stage],
                cwd=paths.root, env=env,
            ).returncode
            manifest = read_manifest(manifest_path)
            if code != 0 or not is_done(manifest, project, stage, expected):
                error = (manifest and manifest.error) or "нет корректного итогового манифеста"
                logger.error("%s/%s: ошибка (код %d): %s", stage, project, code, error)
                return False
        previous = stage
    return True
