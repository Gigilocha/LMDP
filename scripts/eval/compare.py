"""Досчитывает то, чего ещё нет, и собирает comparison.md.

python -m scripts.eval.compare --experiment code/main --run 1

Свои стадии берутся из их eval.json. Чужие модели считаются один раз и лежат в dump/keep/baselines.
"""
import argparse
import json
import os
from pathlib import Path

from lmdp.core.eval.benchmarks.code_bench import load_tasks, run_code_benchmark, saved_results
from lmdp.core.eval.generator import greedy_generator
from lmdp.core.eval.holdout import measure_holdout
from lmdp.core.eval.metrics import measure_retention, save_probe
from lmdp.core.eval.sandbox import check_runner
from lmdp.core.model.loader import load_model_package
from lmdp.monitoring.comparison import fresh, model_names, own_results, read_json, slug, write_comparison
from lmdp.settings.configs.comparison import load_comparison
from lmdp.settings.configs.eval import RULES as RULES_BY_STAGE
from lmdp.settings.device import resolve_device
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import read_yaml
from lmdp.settings.paths import ALL_STAGES, ExperimentPaths, Paths, keep_dir, keep_root

def hf_generator(model, tokenizer, device: str, max_new_tokens: int):
    def generate(prompt: str) -> str:
        # SmolLM2 на переносе в конце промпта сразу выдаёт конец текста:
        # отдаём промпт без него, а из ответа убираем перенос, который уже есть в промпте
        stripped = prompt.rstrip("\n")
        inputs = tokenizer(stripped, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.removeprefix("\n") if stripped != prompt else text

    return generate


def warn_if_broken(path: Path, name: str) -> None:
    """Пустые ответы почти на все задачи это поломка проверки, а не слабая модель."""
    if not path.is_file():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    empty = sum(not row["completion"].strip() for row in rows)
    if rows and empty > 0.9 * len(rows):
        print(f"ВНИМАНИЕ: {name}: {empty} из {len(rows)} ответов пустые, pass@1 недостоверен. "
              f"Смотри поле raw в {path}")


def benchmarks(results: dict, generate, tasks: dict, runner: str, folder: Path, name: str,
               done: Path | None = None) -> None:
    """Дописывает в results только недостающие pass@1."""
    for dataset, items in tasks.items():
        key = f"{dataset}_pass@1"
        if key in results:
            continue
        result = saved_results(done / f"{dataset}.jsonl", items) if done else None
        if result is None:
            answers = folder / f"{name}_{dataset}.jsonl"
            result = run_code_benchmark(generate, items, runner, answers, f"{name} {dataset}")
            warn_if_broken(answers, name)
        results[key] = result["pass@1"]


def missing(results: dict, sets: list[str], probes: Path, datasets: list[str]) -> bool:
    keys = [f"{name}_bpc_all" for name in sets] + [f"{d}_pass@1" for d in datasets]
    keys += [f"retention_{p.stem}" for p in probes.glob("*.jsonl")]
    return any(key not in results for key in keys)


def stage_datasets(configs: Path, name: str) -> list[str]:
    stage = name.split("_")[0]  # mid_v1 -> mid
    path = configs / stage / "eval.yaml"
    if not path.is_file():
        return []
    rule = RULES_BY_STAGE[stage](**read_yaml(path)[f"{stage}_eval"]).code_benchmark
    return rule.datasets if rule.enabled else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, help="по умолчанию последний")
    parser.add_argument("--max-tasks", type=int, help="быстрая проба: результаты чужих моделей не сохраняются")
    parser.add_argument("--refresh", action="store_true", help="пересчитать чужие модели")
    args = parser.parse_args()

    env = get_env_settings()
    if env.hf_token:
        os.environ.setdefault("HF_TOKEN", env.hf_token)
    experiment = ExperimentPaths(args.experiment)
    config = load_comparison(experiment.configs)  # модели, тексты и метрики
    sets, bench = list(config.holdout.sets), config.benchmarks
    run_dir = experiment.run_dir(args.run or experiment.next_run() - 1)
    texts = experiment.cache / "holdout"
    device = resolve_device(env.device)

    # пробы стадий, чей eval прошёл до появления этой метрики; берутся из dump, пока он цел
    keep = keep_dir(run_dir)
    probes = keep / "probes"
    owner = experiment.dump / ".owner"
    ours = owner.is_file() and owner.read_text(encoding="utf-8") == f"{experiment.name}/{run_dir.name}"
    for name in model_names(run_dir):
        if ours and name in ALL_STAGES:
            os.environ["LMDP_RUN_DIR"] = str(run_dir)
            save_probe(Paths(name).work_dir("data") / "dataset" / "val", probes / f"{name}.jsonl")

    # свои стадии проходят бенчмарки, только если это включено в их eval.yaml
    datasets = {n: stage_datasets(experiment.configs, n) for n in model_names(run_dir)}
    own = {n: own_results(run_dir, n, config.holdout) for n in datasets}
    own = {n: r for n, r in own.items() if missing(r, sets, probes, datasets[n])}

    # чужие модели: считается только то, чего нет (новые срезы, новые бенчмарки)
    baselines = keep_root() / "baselines"
    others = {}
    for model in config.models:
        path = baselines / f"{slug(model.name)}.json"
        results = {} if args.refresh else fresh(read_json(path), config.holdout)
        wanted = bench.datasets if model.benchmarks else []
        if missing(results, sets, probes / "-", wanted):
            others[model.name] = (path, results, wanted)

    needed = {d for n, r in own.items() for d in datasets[n] if f"{d}_pass@1" not in r}
    needed |= {d for _, r, wanted in others.values() for d in wanted if f"{d}_pass@1" not in r}
    tasks = {}
    if needed:
        check_runner(bench.runner)  # до загрузки моделей
    for name in {*bench.datasets, *needed}:
        tasks[name] = load_tasks(name, args.max_tasks) if name in needed else []

    for name, results in own.items():
        model, tokenizer = load_model_package(run_dir / "models" / name, device=device)
        results["parameters"] = sum(p.numel() for p in model.parameters())
        if any(f"{s}_bpc_all" not in results for s in sets):
            results |= measure_holdout(model, tokenizer, model.context_length, device, texts, config.holdout)
        results |= measure_retention(model, probes, device, skip=set(results))
        benchmarks(results, greedy_generator(model, tokenizer, device, bench.max_new_tokens),
                   {d: tasks[d] for d in datasets[name]}, bench.runner, keep / "comparison", name,
                   keep / "benchmarks" / name)
        output = run_dir / "manifests" / "comparison" / f"{name}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name, (path, results, wanted) in others.items():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        results["parameters"] = sum(p.numel() for p in model.parameters())
        if any(f"{s}_bpc_all" not in results for s in sets):
            results |= measure_holdout(model, tokenizer, config.context, device, texts, config.holdout)
        benchmarks(results, hf_generator(model, tokenizer, device, bench.max_new_tokens),
                   {d: tasks[d] for d in wanted}, bench.runner, baselines / "answers", path.stem)
        if args.max_tasks is None:
            baselines.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        else:
            print(name, results)

    output = write_comparison(run_dir)
    print(output.read_text(encoding="utf-8"))
    print(f"Файл: {output}")


if __name__ == "__main__":
    main()
