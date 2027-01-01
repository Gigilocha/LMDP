import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from lmdp.settings.paths import ALL_STAGES, Paths, data_env, dataset_dir, shard_glob_pattern, tokenizer_dir
from lmdp.monitoring.manifest import write_final_manifest
from lmdp.core.data.composition import composition, format_table
from lmdp.settings.cli import create_pipeline_parser, STEPS
from lmdp.settings.load import get_config
from lmdp.monitoring.logger import setup_logger, get_logger
from lmdp.monitoring.idempotence import build_step_config_hash, tokenizer_fingerprint, should_skip_step
from lmdp.monitoring.data_manifests.pipeline_manifest import (
    extract_step_summary,
    build_data_flow,
)
from lmdp.monitoring.data_manifests.writer import read_manifest, write_manifest

from scripts.data.stages.build_cleaned import main as run_cleaned
from scripts.data.stages.build_tokenizer import main as run_tokenizer
from scripts.data.stages.tokenized_cleaned import main as run_tokenize
from scripts.data.stages.build_final_dataset import main as run_build_dataset

logger = get_logger(__name__)

STEP_FUNCS = {
    "cleaning": run_cleaned,
    "tokenizer": run_tokenizer,
    "tokenization": run_tokenize,
    "dataset": run_build_dataset,
}
STEP_LABELS = {
    "cleaning": "A: ОЧИСТКА",
    "tokenizer": "B: ТОКЕНИЗАТОР",
    "tokenization": "C: ТОКЕНИЗАЦИЯ",
    "dataset": "D: ДАТАСЕТ",
}


def step_manifest_for(env, step: str) -> Path:
    if step == "tokenizer":
        return env.tokenizer_manifest
    # Маппинг: имя шага -> имя файла манифеста
    manifest_names = {
        "cleaning": "cleaning_manifest.json",
        "tokenization": "tokenized_manifest.json",  
        "dataset": "dataset_manifest.json",
    }
    return env.stages_manifests_dir / manifest_names[step]


def read_tokenizer_fp(env) -> str | None:
    manifest_path = env.tokenizer_manifest
    if not manifest_path.exists():
        return None
    manifest = read_manifest(manifest_path)
    return tokenizer_fingerprint(manifest) if manifest else None


def get_step_hash(step: str, stage: str, config, tok_fp: str | None) -> str:
    if step == "tokenizer":
        return build_step_config_hash("pt", "tokenizer",
                                      data=config.data, cleaning=config.cleaning)
    if step == "cleaning":
        return build_step_config_hash(stage, "cleaning",
                                      data=config.data, cleaning=config.cleaning)
    return build_step_config_hash(stage, step, data=config.data, tokenizer_fp=tok_fp)


def artifacts_ok(root: Path, stage: str, step: str) -> bool:
    if step == "tokenizer":
        return (tokenizer_dir(root) / "tokenizer.json").exists()
    if step == "tokenization":
        return any((root / "tokenized").rglob(shard_glob_pattern()))
    if step == "dataset":
        if stage == "align":
            return all((dataset_dir(root, s) / "preferences.parquet").exists()
                       for s in ("train", "val"))
        return all((dataset_dir(root, s) / "data.bin").exists()
                   for s in ("train", "val"))
    if step == "cleaning":
        return any((root / "cleaned").rglob(shard_glob_pattern()))
    return True


def list_steps_status(env, root: Path, stage: str, config) -> None:
    logger.info("=== СТАТУС ШАГОВ (stage=%s) ===", stage)
    tok_fp = read_tokenizer_fp(env)
    for step in STEPS:
        manifest_path = step_manifest_for(env, step)
        step_hash = get_step_hash(step, stage, config, tok_fp)
        if manifest_path.exists() and should_skip_step(manifest_path, step_hash) \
                and artifacts_ok(root, stage, step):
            status = "✓ ВЫПОЛНЕН (актуален)"
        elif manifest_path.exists():
            status = "⚠ ВЫПОЛНЕН (требует пересборки)"
        else:
            status = "✗ НЕ ВЫПОЛНЕН"
        logger.info("  %s: %s", STEP_LABELS[step], status)


def summarize_steps(env) -> dict:
    """Сводка по шагам для data.json (раньше это был отдельный pipeline_manifest)."""
    manifests = {step: read_manifest(path) for step in STEPS
                 if (path := step_manifest_for(env, step)).exists()}
    return {
        "steps": {step: extract_step_summary(m, step) for step, m in manifests.items()},
        "data_flow": build_data_flow(manifests.get("cleaning"), manifests.get("tokenizer"),
                                     manifests.get("tokenization"), manifests.get("dataset")),
    }


def move_old_tokenizer_manifest(paths: Paths) -> None:
    """Раньше манифест копировался в каждую стадию: оставляем один на уровне запуска."""
    for old in sorted((paths.run / "manifests").glob("*/data/tokenizer_manifest.json"),
                      key=lambda p: p.parent.parent.name != "pt"):
        if not paths.tokenizer_manifest.exists() and old.parent.parent.name == "pt":
            old.replace(paths.tokenizer_manifest)
        elif paths.tokenizer_manifest.exists():
            old.unlink()


def reuse_pt_tokenizer(paths: Paths) -> None:
    """Токенизатор обучается только на pt, остальные стадии берут его копию."""
    source = paths.work_dir("data", stage="pt") / "tokenizer"
    manifest = paths.tokenizer_manifest
    if not manifest.exists() or not source.exists():
        raise FileNotFoundError(f"Нет токенизатора стадии pt: {manifest}. Сначала прогони pt.")
    shutil.copytree(source, paths.work_dir("data") / "tokenizer", dirs_exist_ok=True)


def main() -> int:
    args = create_pipeline_parser().parse_args()
    paths = Paths(args.stage)
    move_old_tokenizer_manifest(paths)
    info = {"project": "data", "stage": args.stage, "inputs": {"configs": paths.configs}}
    dry = args.dry_run or args.list_stages
    try:
        if args.stage != "pt" and not dry:
            reuse_pt_tokenizer(paths)
        if args.stage != "rlvr":
            code = run_pipeline(args)
        else:
            if not dry:
                from lmdp.core.data.rlvr import build_rlvr_tasks

                stats = build_rlvr_tasks(paths.configs / "rlvr" / "data.yaml",
                                         paths.work_dir("data"), data_env(args.stage).hf_token)
                info["metrics"] = stats
            code = 0
    except Exception as error:
        write_final_manifest(paths.manifest("data"), status="failed", error=str(error), **info)
        raise
    if not dry:
        work = paths.work_dir("data")
        if args.stage != "rlvr" and code == 0:
            info["metrics"] = summarize_steps(data_env(args.stage))
            made = composition(work / "dataset", get_config(args.stage).data.languages)
            info["metrics"]["composition"] = made
            logger.info("\n%s", "\n".join(format_table(made)))
        write_final_manifest(
            paths.manifest("data"), status="completed" if code == 0 else "failed",
            outputs={"dataset": work / "dataset", "tokenizer": work / "tokenizer"},
            error=None if code == 0 else f"pipeline завершился с кодом {code}, см. {work / 'logs'}",
            **info,
        )
    return code


def run_pipeline(args) -> int:

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    env = data_env(args.stage)
    setup_logger("data", env.logs_dir / "data.log", "DEBUG" if args.verbose else "INFO")

    config = get_config(args.stage)
    root = env.output_dir

    if args.list_stages:
        list_steps_status(env, root, args.stage, config)
        return 0

    steps_to_run = args.steps or list(STEPS)
    if args.stage != "pt":
        steps_to_run = [s for s in steps_to_run if s != "tokenizer"]
    tok_fp = read_tokenizer_fp(env)

    needs_tok = {"tokenization", "dataset"} & set(steps_to_run)
    if needs_tok and tok_fp is None and "tokenizer" not in steps_to_run:
        logger.error("Шаги %s требуют токенизатор, но его манифест не найден. "
                     "Запусти сначала: --steps tokenizer (или полный прогон pt).",
                     ", ".join(sorted(needs_tok)))
        return 1

    logger.info("=" * 70)
    logger.info("ЗАПУСК ПАЙПЛАЙНА | run_id=%s | stage=%s", run_id, args.stage)
    logger.info("Шаги: %s", ", ".join(steps_to_run))
    logger.info("Output: %s", root)
    if args.dry_run:
        logger.info("РЕЖИМ DRY-RUN")
    if args.force:
        logger.info("РЕЖИМ FORCE: идемпотентность отключена")
    logger.info("=" * 70)

    total_start = time.perf_counter()
    completed = []

    for step in steps_to_run:
        label = STEP_LABELS[step]
        manifest_path = step_manifest_for(env, step)
        step_hash = get_step_hash(step, args.stage, config, tok_fp)

        if not args.force and should_skip_step(manifest_path, step_hash) \
                and artifacts_ok(root, args.stage, step):
            logger.info("--- %s (ПРОПУЩЕН, актуален) ---", label)
            completed.append(step)
            continue

        logger.info("--- ЗАПУСК: %s ---", label)
        step_start = time.perf_counter()
        if args.dry_run:
            logger.info("[DRY-RUN] Будет выполнен шаг: %s", label)
            completed.append(step)
            continue
        try:
            STEP_FUNCS[step](stage=args.stage)
            logger.info("✓ %s завершён за %.1fs", label, time.perf_counter() - step_start)
            completed.append(step)
        except Exception as e:
            logger.error("✗ %s упал: %s", label, e)
            logger.exception("Stack trace:")
            return 1
        if step == "tokenizer":
            tok_fp = read_tokenizer_fp(env)

    logger.info("=" * 70)
    logger.info("ПАЙПЛАЙН ЗАВЕРШЕН: %d/%d шагов за %.1fs",
                len(completed), len(steps_to_run), time.perf_counter() - total_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())