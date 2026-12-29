import os
import sys
import shutil
import time
from datetime import datetime, timezone

from lmdp.settings.cli import parse_stage_argv
from lmdp.settings.load import get_config
from lmdp.settings.paths import data_env
from lmdp.monitoring.logger import get_logger
from lmdp.monitoring.idempotence import (
    build_resource_hash,
    build_cleaning_hash,
    build_step_config_hash,
    should_skip_source,
    write_success_marker,
    read_success_marker,
)
from lmdp.settings.paths import (
    stage_dir,
    cleaned_source_split_dir,
    step_manifest_path,
    shard_glob_pattern,
    dropped_samples_dir,
)
from lmdp.monitoring.data_manifests.cleaning_manifest import (
    build_cleaned_manifest,
    write_dropped_samples,
)
from lmdp.monitoring.data_manifests.writer import write_manifest
from lmdp.core.data.cleaning.pipeline import build_cleaners
from lmdp.core.data.cleaning.dedup.exact import ExactDeduplicator
from lmdp.core.data.cleaning.dedup.fuzzy import FuzzyDeduplicator
from lmdp.core.data.io.writers.writer import Writer
from lmdp.core.data.io.loaders.pt import load_documents
from lmdp.core.data.io.loaders.sft import load_sft_documents
from lmdp.core.data.io.loaders.align import load_alignment_documents
from lmdp.core.data.sampling.budget import compute_budget
from lmdp.core.data.sampling.sampler import sample_source, sample_dpo_source


logger = get_logger(__name__)

# Диспетчер загрузчиков: стадия -> как получить поток документов
LOADERS = {
    "pt":  lambda sc, lc, ln, tok: load_documents(ln, lc, sc, tok),
    "mid": lambda sc, lc, ln, tok: load_documents(ln, lc, sc, tok),
    "sft": lambda sc, lc, ln, tok: load_sft_documents(sc, ln, tok),
    "align": lambda sc, lc, ln, tok: load_alignment_documents(sc, ln, tok),
}


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def active_rules(rules_cfg: dict) -> dict:
    result = {}
    for name, params in rules_cfg.items():
        if not params.get("enabled", False):
            continue
        result[name] = {k: v for k, v in params.items() if k != "enabled"}
    return result


def register_shortfall(shortfalls: list, lang: str, source: str,
                       written_total: int, budget: int) -> bool:
    """Фиксирует недобор по бюджету. Общая логика для новых и пропущенных источников."""
    if written_total >= budget:
        return False
    shortfalls.append({
        "lang": lang,
        "source": source,
        "written": written_total,
        "budget": budget,
        "completion_pct": round(written_total / budget * 100, 2) if budget else 0.0,
    })
    return True


def build_summary(written_by_source: dict, skipped_sources: list[str]) -> dict:
    """Сводка по всем источникам, в том числе готовым с прошлого запуска."""
    drop_reasons: dict[str, int] = {}
    docs_written = chars_written = 0
    for splits in written_by_source.values():
        for reason, count in splits.get("train", {}).get("dropped", {}).items():
            drop_reasons[reason] = drop_reasons.get(reason, 0) + count
        for stats in splits.values():
            docs_written += stats.get("docs", 0)
            chars_written += stats.get("chars", 0)

    total_dropped = sum(drop_reasons.values())
    return {
        "total_docs_processed": docs_written + total_dropped,
        "total_docs_written": docs_written,
        "total_docs_dropped": total_dropped,
        "total_chars_written": chars_written,
        "drop_reasons": drop_reasons,
        "sources_skipped": skipped_sources,
    }


def drop_counts(cleaner, exact_dedup, fuzzy_dedup) -> dict[str, int]:
    """Счётчики отсева на текущий момент: по разнице до и после считается один источник."""
    counts = {rule: getattr(stats, "dropped", 0) for rule, stats in cleaner.stats.items()}
    counts["exact_dedup"] = exact_dedup.dropped
    counts["fuzzy_dedup"] = fuzzy_dedup.dropped
    return counts


def split_has_shards(base, lang: str, source: str, split: str) -> bool:
    """Маркер без шардов = недоверенный маркер."""
    d = cleaned_source_split_dir(base, lang, source, split)
    return d.exists() and any(d.glob(shard_glob_pattern()))


def main(stage: str = "pt") -> int:
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    config = get_config(stage=stage)
    env = data_env(stage)
    token = env.hf_token or None
    if token:
        os.environ.setdefault("HF_TOKEN", token)

    base = env.output_dir

    run_id = make_run_id()
    logger.info("stage=%s run_id=%s output=%s", stage, run_id, base)

    loader = LOADERS.get(stage)
    if loader is None:
        raise NotImplementedError(f"Загрузчик для стадии {stage!r} ещё не реализован")

    languages_cfg = config.data.model_dump()["languages"]
    cleaning_cfg = config.cleaning.model_dump(exclude_none=True)
    cleaners = build_cleaners(cleaning_cfg, languages_cfg)

    budget = compute_budget(
        target_tokens=config.data.target_tokens,
        overshoot=config.data.overshoot,
        languages=languages_cfg,
    )
    logger.info("budget: total=%d chars, per_lang=%s", budget.total_chars, budget.chars_per_lang)

    shard_bytes = config.data.shard_size_mb * 1024 * 1024
    exact_dedup = ExactDeduplicator()
    fuzzy_dedup = FuzzyDeduplicator(threshold=0.8)

    written_by_source: dict = {}
    all_planned: dict = {}
    all_shortfalls: list = []
    skipped_sources: list[str] = []
    dedup_samples: dict[str, list[str]] = {}
    rebuilt_languages: set[str] = set()

    for lang_name, lang_cfg in languages_cfg.items():
        lang_budget = budget.chars_per_lang[lang_name]
        logger.info("[%s] start, budget=%d chars", lang_name, lang_budget)

        for source_cfg in lang_cfg["sources"]:
            source_name = source_cfg["name"]
            key = f"{lang_name}/{source_name}"
            src_budget = int(lang_budget * source_cfg["weight"])
            all_planned[key] = src_budget

            # Полный состав хеша: конфиг источника + бюджет + разбиение
            resource_hash = build_resource_hash(
                source_cfg,
                budget_chars=src_budget,
                val_split_ratio=config.data.val_split_ratio,
                split_salt=config.data.split_salt,
                seed=config.data.seed,
            )
            cleaning_rules = cleaning_cfg.get(f"{lang_cfg['profile']}_rules", {})
            cleaning_hash = build_cleaning_hash(cleaning_rules, lang_name)

            train_done = (
                should_skip_source(base, lang_name, source_name, "train",
                                   resource_hash, cleaning_hash)
                and split_has_shards(base, lang_name, source_name, "train")
            )
            val_done = (
                should_skip_source(base, lang_name, source_name, "val",
                                   resource_hash, cleaning_hash)
                and split_has_shards(base, lang_name, source_name, "val")
            )

            if train_done and val_done:
                logger.info("[%s/%s] источник уже обработан (ПРОПУЩЕН)", lang_name, source_name)
                train_marker = read_success_marker(base, lang_name, source_name, "train") or {}
                val_marker = read_success_marker(base, lang_name, source_name, "val") or {}
                written_by_source[key] = {
                    "train": train_marker.get("stats", {}),
                    "val": val_marker.get("stats", {}),
                }
                skipped_sources.append(key)
                restored_total = (
                    written_by_source[key]["train"].get("chars", 0)
                    + written_by_source[key]["val"].get("chars", 0)
                )
                register_shortfall(all_shortfalls, lang_name, source_name,
                                   restored_total, src_budget)
                continue

            if train_done != val_done:
                logger.warning("[%s/%s] готов только один сплит — пересборка целиком",
                               lang_name, source_name)

            # Чистим каталоги ПЕРЕД пересборкой: осиротевшие шарды не должны выжить
            for split in ("train", "val"):
                d = cleaned_source_split_dir(base, lang_name, source_name, split)
                if d.exists():
                    shutil.rmtree(d)

            train_writer = Writer(
                cleaned_source_split_dir(base, lang_name, source_name, "train"), shard_bytes)
            val_writer = Writer(
                cleaned_source_split_dir(base, lang_name, source_name, "val"), shard_bytes)

            if lang_name not in rebuilt_languages:
                shutil.rmtree(dropped_samples_dir(base, lang_name), ignore_errors=True)
                rebuilt_languages.add(lang_name)
            before = drop_counts(cleaners[lang_name], exact_dedup, fuzzy_dedup)
            source_start = time.perf_counter()

            docs = loader(source_cfg, lang_cfg, lang_name, token)
            if stage == "align":
                written = sample_dpo_source(
                    docs=docs,
                    cleaner=cleaners[lang_name],
                    budget_chars=src_budget,
                    train_writer=train_writer,
                    val_writer=val_writer,
                    val_split_ratio=config.data.val_split_ratio,
                    split_salt=config.data.split_salt,
                    exact_dedup=exact_dedup,
                    fuzzy_dedup=fuzzy_dedup,
                    dedup_samples=dedup_samples,
                )
            else:
                written = sample_source(
                    docs=docs,
                    cleaner=cleaners[lang_name],
                    budget_chars=src_budget,
                    train_writer=train_writer,
                    val_writer=val_writer,
                    val_split_ratio=config.data.val_split_ratio,
                    split_salt=config.data.split_salt,
                    exact_dedup=exact_dedup,
                    fuzzy_dedup=fuzzy_dedup,
                    dedup_samples=dedup_samples,
                )
            train_writer.flush()
            val_writer.flush()

            train_stats = {**written["train"],
                           "shards": train_writer.shard_id,
                           "bytes": train_writer.total_bytes}
            val_stats = {**written["val"],
                         "shards": val_writer.shard_id,
                         "bytes": val_writer.total_bytes}
            after = drop_counts(cleaners[lang_name], exact_dedup, fuzzy_dedup)
            train_stats["dropped"] = {k: v - before.get(k, 0) for k, v in after.items() if v > before.get(k, 0)}
            train_stats["seconds"] = round(time.perf_counter() - source_start, 1)
            written_by_source[key] = {"train": train_stats, "val": val_stats}

            # Источник пересобран целиком -> маркеры пишем БЕЗУСЛОВНО
            write_success_marker(base, lang_name, source_name, "train",
                                 resource_hash, cleaning_hash, stats=train_stats)
            write_success_marker(base, lang_name, source_name, "val",
                                 resource_hash, cleaning_hash, stats=val_stats)

            write_dropped_samples(base, cleaners, dedup_samples)  # сразу: следующий источник может упасть

            written_total = train_stats["chars"] + val_stats["chars"]
            if register_shortfall(all_shortfalls, lang_name, source_name,
                                  written_total, src_budget):
                logger.warning("[%s/%s] shortfall: %d/%d chars",
                               lang_name, source_name, written_total, src_budget)
            else:
                logger.info("[%s/%s] written %d/%d chars",
                            lang_name, source_name, written_total, src_budget)

    finished_at = datetime.now(timezone.utc)
    timing = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(time.perf_counter() - t0, 2),
        # чистое время по всем источникам, включая прошлые запуски
        "sources_seconds": round(sum(s["train"].get("seconds", 0) for s in written_by_source.values()), 1),
    }

    manifest = build_cleaned_manifest(
        run_id=run_id,
        stage=stage,
        cleaning_rules={
            prof: active_rules(cleaning_cfg[f"{prof}_rules"])
            for prof in ("prose", "code")
            if f"{prof}_rules" in cleaning_cfg
        },
        cleaning_params={
            "val_split_ratio": config.data.val_split_ratio,
            "split_salt": config.data.split_salt,
        },
        written_by_source=written_by_source,
        planned_by_lang=all_planned,
        shortfalls=all_shortfalls,
        config_hash=build_step_config_hash(stage, "cleaning",
                                           data=config.data,
                                           cleaning=config.cleaning),
        summary=build_summary(written_by_source, skipped_sources),
        timing=timing,
    )
    manifest_path = env.stages_manifests_dir / "cleaning_manifest.json"
    write_manifest(manifest_path, manifest)
    logger.info("done in %.1fs: manifest=%s", timing["duration_seconds"], manifest_path)
    return 0


if __name__ == "__main__":
    stage, args = parse_stage_argv("Очистка данных стадии обучения")
    sys.exit(main(stage=stage))