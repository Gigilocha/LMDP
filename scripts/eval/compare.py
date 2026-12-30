"""Досчитывает то, чего ещё нет, и собирает comparison.md.

python -m scripts.eval.compare --experiment code_main --run 1

Свои стадии берутся из их eval.json. Чужие модели считаются один раз и лежат в experiments/baselines.
"""
import argparse
import json
import os
from pathlib import Path

from lmdp.core.eval.benchmarks.code_bench import load_tasks, run_code_benchmark, saved_results
from lmdp.core.eval.generator import greedy_generator
from lmdp.core.eval.holdout import SETS, measure_holdout
from lmdp.core.eval.metrics import measure_retention, save_probe
from lmdp.core.eval.sandbox import check_runner
from lmdp.core.model.loader import load_model_package
from lmdp.monitoring.comparison import model_names, own_results, write_comparison
from lmdp.settings.configs.eval import CodeBenchmarkRules
from lmdp.settings.device import resolve_device
from lmdp.settings.env import get_env_settings
from lmdp.settings.paths import ALL_STAGES, PROJECT_ROOT, ExperimentPaths, Paths

EXPERIMENTS = PROJECT_ROOT / "experiments"
RULES = CodeBenchmarkRules()  # те же задачи и длина ответа, что в eval
BASELINE_CONTEXT = 1024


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


def missing(results: dict, probes: Path) -> bool:
    keys = [f"{name}_bpc_all" for name in SETS] + [f"{d}_pass@1" for d in RULES.datasets]
    keys += [f"retention_{p.stem}" for p in probes.glob("*.jsonl")]
    return any(key not in results for key in keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, help="по умолчанию последний")
    parser.add_argument("--models", nargs="*", default=["HuggingFaceTB/SmolLM2-135M"])
    parser.add_argument("--runner", choices=("docker", "local"), default="docker")
    parser.add_argument("--max-tasks", type=int, help="быстрая проба: результаты чужих моделей не сохраняются")
    parser.add_argument("--refresh", action="store_true", help="пересчитать чужие модели")
    args = parser.parse_args()

    env = get_env_settings()
    if env.hf_token:
        os.environ.setdefault("HF_TOKEN", env.hf_token)
    experiment = ExperimentPaths(args.experiment)
    run_dir = experiment.run_dir(args.run or experiment.next_run() - 1)
    holdout = EXPERIMENTS / "holdout"
    device = resolve_device(env.device)

    # пробы стадий, чей eval прошёл до появления этой метрики; берутся из dump, пока он цел
    probes = run_dir / "probes"
    for name in model_names(run_dir):
        if name in ALL_STAGES:
            os.environ["LMDP_RUN_DIR"] = str(run_dir)
            save_probe(Paths(name).work_dir("data") / "dataset" / "val", probes / f"{name}.jsonl")

    own = [n for n in model_names(run_dir) if missing(own_results(run_dir, n), probes)]
    baselines = EXPERIMENTS / "baselines"
    others = [m for m in args.models
              if args.refresh or not (baselines / f"{m.replace('/', '__')}.json").is_file()]
    tasks = {}
    need_tasks = others or any(f"{d}_pass@1" not in own_results(run_dir, n) for n in own for d in RULES.datasets)
    if need_tasks:
        check_runner(args.runner)  # до загрузки моделей
        tasks = {name: load_tasks(name, args.max_tasks) for name in RULES.datasets}

    for name in own:  # стадии, у которых eval не всё посчитал (запуски до этого патча)
        model, tokenizer = load_model_package(run_dir / "models" / name, device=device)
        results = own_results(run_dir, name)
        results["parameters"] = sum(p.numel() for p in model.parameters())
        if any(f"{s}_bpc_all" not in results for s in SETS):
            results |= measure_holdout(model, tokenizer, model.context_length, device, holdout)
        results |= measure_retention(model, probes, device, skip=set(results))
        benchmarks(results, greedy_generator(model, tokenizer, device, RULES.max_new_tokens), tasks,
                   args.runner, run_dir / "comparison", name, run_dir / "manifests" / name / "benchmarks")
        output = run_dir / "comparison" / f"{name}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name in others:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        slug = name.replace("/", "__")
        results = {"parameters": sum(p.numel() for p in model.parameters())}
        results |= measure_holdout(model, tokenizer, BASELINE_CONTEXT, device, holdout)
        benchmarks(results, hf_generator(model, tokenizer, device, RULES.max_new_tokens), tasks,
                   args.runner, baselines / "answers", slug)
        if args.max_tasks is None:
            baselines.mkdir(parents=True, exist_ok=True)
            (baselines / f"{slug}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        else:
            print(name, results)

    output = write_comparison(run_dir)
    print(output.read_text(encoding="utf-8"))
    print(f"Файл: {output}")


if __name__ == "__main__":
    main()
