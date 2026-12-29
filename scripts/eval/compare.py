"""Своя модель против моделей с HF на одних и тех же задачах и текстах.

python -m scripts.eval.compare --experiment code_main --run 1 --models HuggingFaceTB/SmolLM2-135M
"""
import json
import os

import torch

from lmdp.core.eval.benchmarks.code_bench import load_tasks, run_code_benchmark, saved_results
from lmdp.core.eval.generator import greedy_generator
from lmdp.core.eval.holdout import build_holdout
from lmdp.core.eval.metrics import text_bits_per_char
from lmdp.core.eval.sandbox import check_runner
from lmdp.core.eval.texts import read_eval_texts, save_eval_texts
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import load_eval_config
from lmdp.settings.paths import Paths
from scripts.eval.common import load, run_parser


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


def warn_if_broken(path, name: str) -> None:
    """Пустые ответы почти на все задачи это поломка проверки, а не слабая модель."""
    if not path.is_file():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    empty = sum(not row["completion"].strip() for row in rows)
    if rows and empty > 0.9 * len(rows):
        print(f"ВНИМАНИЕ: {name}: {empty} из {len(rows)} ответов пустые, pass@1 недостоверен. "
              f"Смотри поле raw в {path}")


def main() -> None:
    parser = run_parser("pt")
    parser.add_argument("--models", nargs="+", default=["HuggingFaceTB/SmolLM2-135M"])
    parser.add_argument("--runner", choices=("docker", "local"), default="docker")
    parser.add_argument("--max-tasks", type=int, help="для быстрой пробы")
    args = parser.parse_args()
    check_runner(args.runner)  # до загрузки моделей

    token = get_env_settings().hf_token
    if token:
        os.environ.setdefault("HF_TOKEN", token)
    own, own_tokenizer, _, device = load(args)
    paths = Paths(args.stage)
    rules = load_eval_config(paths).rules.code_benchmark
    out = paths.run / "comparison" / args.stage
    texts_path = paths.run / "eval_texts.jsonl"
    if not texts_path.exists():
        save_eval_texts(paths.work_dir("data") / "dataset" / "val", own_tokenizer, texts_path)
    texts = read_eval_texts(texts_path)
    holdout = build_holdout(paths.run / "holdout_texts.jsonl")
    tasks = {name: load_tasks(name, args.max_tasks) for name in rules.datasets}

    report = {}
    for name in ["own", *args.models]:
        if name == "own":
            model, tokenizer, context = own, own_tokenizer, own.context_length
            generate = greedy_generator(model, tokenizer, device, rules.max_new_tokens)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
            context = own.context_length  # одинаковое окно для честности
            generate = hf_generator(model, tokenizer, device, rules.max_new_tokens)
        slug = name.replace("/", "__")
        report[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                        **text_bits_per_char(model, tokenizer, texts, context, device)}
        independent = text_bits_per_char(model, tokenizer, holdout, context, device)
        report[name] |= {f"holdout_{key}": value for key, value in independent.items()}
        for dataset, items in tasks.items():
            # свою модель eval уже проверил на этих задачах: второй раз не считаем
            done = paths.run / "manifests" / args.stage / "benchmarks" / f"{dataset}.jsonl"
            result = saved_results(done, items) if name == "own" else None
            if result is None:
                result = run_code_benchmark(generate, items, args.runner,
                                            out / f"{slug}_{dataset}.jsonl", f"{slug} {dataset}")
            report[name][f"{dataset}_pass@1"] = round(result["pass@1"], 4)
            warn_if_broken(out / f"{slug}_{dataset}.jsonl", name)
        print(name, report[name])

    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Отчёт: {out / 'comparison.json'}")


if __name__ == "__main__":
    main()
