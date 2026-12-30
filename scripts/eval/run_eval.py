"""EVAL: оценивает готовую модель одной стадии."""
import argparse
import sys
from pathlib import Path

import torch

from lmdp.core.eval.benchmarks.code_bench import load_tasks, run_code_benchmark
from lmdp.core.eval.generator import greedy_generator
from lmdp.core.eval.sandbox import check_runner
from lmdp.core.eval.holdout import measure_holdout
from lmdp.core.generate.engine import generate_text
from lmdp.monitoring.manifest import write_final_manifest
from lmdp.monitoring.logger import setup_logger
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import read_yaml
from lmdp.settings.paths import ALL_STAGES, Paths


SEED = 42
CHAT_STAGES = ("sft", "align", "rlvr")


def as_prompt(stage: str, text: str) -> str:
    # после sft модель ждёт формат диалога, до этого просто продолжает текст
    return f"<|user_start|>\n{text}\n<|assistant_start|>\n" if stage in CHAT_STAGES else text


def write_samples(paths: Paths, model, tokenizer, config, device) -> Path:
    prompts = read_yaml(paths.configs / paths.stage / "prompts.yaml")["prompts"]
    blocks = [f"# Примеры генерации, стадия {paths.stage}\n"]
    for i, prompt in enumerate(prompts[:config.rules.generation_samples.num_samples], 1):
        torch.manual_seed(SEED)  # одинаковый seed: запуски можно сравнивать
        text = generate_text(model, tokenizer, as_prompt(paths.stage, prompt),
                             config.generate, device=device).text
        blocks.append(f"## {i}\n\nПромпт:\n\n```\n{prompt.rstrip()}\n```\n\nОтвет:\n\n````\n{text}\n````\n")
    output = paths.run / "manifests" / paths.stage / "samples.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(blocks), encoding="utf-8")
    return output


def run_code(paths, model, tokenizer, rule, device, metrics, skipped, logger) -> None:
    # ошибка бенчмарка не должна ронять eval: остальные метрики уже посчитаны
    try:
        check_runner(rule.runner)
        generate = greedy_generator(model, tokenizer, device, rule.max_new_tokens)
        folder = paths.run / "manifests" / paths.stage / "benchmarks"
        for name in rule.datasets:
            result = run_code_benchmark(generate, load_tasks(name, rule.max_tasks), rule.runner,
                                        folder / f"{name}.jsonl", name)
            metrics[f"{name}_pass@1"] = result["pass@1"]
            logger.info("%s: pass@1=%.4f (%d из %d)", name, result["pass@1"], result["passed"], result["total"])
    except Exception as error:
        logger.exception("Бенчмарк кода не выполнен")
        skipped.append(f"code_benchmark: {error}")


def evaluate(paths: Paths, logger) -> tuple[dict, dict]:
    from lmdp.settings.device import resolve_device

    from lmdp.settings.load import load_eval_config
    from lmdp.core.eval.metrics import compute_perplexity, measure_retention, save_probe
    from lmdp.core.eval import tasks
    from lmdp.monitoring.telemetry import TelemetryCollector, TelemetryConfig
    from lmdp.core.model.loader import load_model_package

    config = load_eval_config(paths)
    rules = config.rules
    device = resolve_device(get_env_settings().device)
    model, tokenizer = load_model_package(paths.model_dir(), device=device)
    outputs, metrics, skipped = {}, {}, []

    val = paths.work_dir("data") / "dataset" / "val"
    val_bin = val / "data.bin"
    max_new = config.generate.max_new_tokens
    if rules.perplexity.enabled and val_bin.exists():
        metrics |= compute_perplexity(
            model, val_bin,
            context_length=rules.perplexity.context_length or model.context_length,
            batch_size=rules.perplexity.batch_size, device=device,
            max_batches=rules.perplexity.max_batches,
        )
    elif rules.perplexity.enabled:
        skipped.append("perplexity: нет val/data.bin")

    if rules.benchmark.enabled:
        from lmdp.core.eval.benchmarks.mc_bench import MultipleChoiceBenchmark

        metrics["benchmarks"] = []
        limit = rules.benchmark.max_samples or 100
        for language, group in config.benchmarks.languages.items():
            for source in group.sources:
                if source.type == "qa":
                    result = tasks.qa_accuracy(model, tokenizer, source, limit, max_new, device)
                else:
                    settings = source.model_dump() | {"max_samples": limit}
                    result = MultipleChoiceBenchmark(settings).evaluate(model, tokenizer, device=device)
                metrics["benchmarks"].append({"language": language, **result})
                metrics[f"accuracy_{source.name}"] = result["accuracy"]

    if rules.generation_samples.enabled:
        outputs["samples"] = write_samples(paths, model, tokenizer, config, device)
        logger.info("Примеры генерации: %s", outputs["samples"])

    if tokenizer is not None:
        try:  # без сети эти метрики пропускаются, остальные не теряются
            metrics |= measure_holdout(model, tokenizer, model.context_length, device,
                                       paths.run.parent.parent / "holdout")
        except Exception as error:
            logger.exception("Независимый набор не посчитан")
            skipped.append(f"holdout: {error}")

    # забывание: эта модель на пробах своей и всех прошлых стадий
    probes = paths.run / "probes"
    save_probe(val, probes / f"{paths.stage}.jsonl")
    metrics |= measure_retention(model, probes, device)

    if rules.code_benchmark.enabled:
        run_code(paths, model, tokenizer, rules.code_benchmark, device, metrics, skipped, logger)

    rule = getattr(rules, "instruction_following", None)
    if rule is not None and rule.enabled:
        value = None
        if rule.metric == "judge":
            skipped.append("instruction_following: metric=judge не реализована")
        elif val_bin.exists():
            value = tasks.instruction_following(model, tokenizer, val, rule.metric,
                                                rules.generation_samples.num_samples * 10, max_new, device)
            if value is None:
                skipped.append("instruction_following: в val нет диалогов")
        else:
            skipped.append("instruction_following: нет val/data.bin")
        if value is not None:
            metrics[f"instruction_{rule.metric}"] = value

    rule = getattr(rules, "preference_accuracy", None)
    if rule is not None and rule.enabled:
        pairs = val / "preferences.parquet"
        value = tasks.preference_accuracy(model, tokenizer, pairs, 500, device) if pairs.exists() else None
        if value is None:
            skipped.append("preference_accuracy: на этой стадии нет пар")
        else:
            metrics["preference_accuracy"] = value

    if (val / "tasks.parquet").exists():
        value = tasks.verifiable_accuracy(model, tokenizer, val / "tasks.parquet", 200, max_new, device)
        if value is not None:
            metrics["verifiable_accuracy"] = value

    if rules.occupancy.enabled:
        telemetry = TelemetryCollector(
            TelemetryConfig(memory_probe=rules.occupancy.memory_probe), stage=paths.stage)
        telemetry.stage_start()
        for i in range(rules.occupancy.num_prompts):
            with telemetry.request(f"req_{i}", prompt_tokens=10, task_type="generate") as handle:
                generate_text(model, tokenizer, "Москва — это", config.generate,
                              device=device, telemetry_handle=handle)
        metrics["efficiency"] = telemetry.finish()

    for note in skipped:
        logger.warning("Пропущено: %s", note)
    if skipped:
        metrics["skipped"] = skipped
    return outputs, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="LMDP EVAL")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    logger = setup_logger("eval", paths.work_dir("eval") / "logs" / "eval.log")
    info = {"project": "eval", "stage": stage, "inputs": {"model": paths.model_dir()}}
    try:
        outputs, metrics = evaluate(paths, logger)
    except Exception as error:
        write_final_manifest(paths.manifest("eval"), status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest("eval"), status="completed", outputs=outputs, metrics=metrics, **info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
