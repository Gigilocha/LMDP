"""Своя модель против моделей с HF на одних и тех же задачах и текстах.

python -m scripts.eval.compare --experiment code_main --run 1 --models HuggingFaceTB/SmolLM2-135M
"""
import json
import math
import os

import torch

from lmdp.core.eval.benchmarks.code_bench import load_tasks, run_code_benchmark
from lmdp.core.eval.generator import greedy_generator
from lmdp.core.eval.sandbox import check_runner
from lmdp.core.eval.texts import read_eval_texts, save_eval_texts
from lmdp.monitoring.progress import progress_bar
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import load_eval_config
from lmdp.settings.paths import Paths
from scripts.eval.common import load, run_parser


@torch.inference_mode()
def bits_per_char(model, tokenizer, texts: list[dict], context: int, device: str) -> dict:
    """Сравнимо между разными токенизаторами, в отличие от perplexity."""
    totals: dict[str, list[float]] = {}
    for item in progress_bar(texts, desc="bits/char"):
        start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        ids = [start] + tokenizer(item["text"], add_special_tokens=False)["input_ids"]
        nll = 0.0
        for i in range(0, len(ids) - 1, context - 1):  # длинный текст по окнам
            window = torch.tensor([ids[i:i + context]], device=device)
            output = model(window[:, :-1])
            logits = getattr(output, "logits", output).float()
            nll += torch.nn.functional.cross_entropy(logits[0], window[0, 1:], reduction="sum").item()
        for key in (item["language"], "all"):
            total = totals.setdefault(key, [0.0, 0])
            total[0] += nll
            total[1] += len(item["text"])
    return {f"bpc_{k}": round(nll / math.log(2) / chars, 4) for k, (nll, chars) in totals.items()}


def hf_generator(model, tokenizer, device: str, max_new_tokens: int):
    def generate(prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate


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
                        **bits_per_char(model, tokenizer, texts, context, device)}
        for dataset, items in tasks.items():
            result = run_code_benchmark(generate, items, args.runner,
                                        out / f"{slug}_{dataset}.jsonl", f"{slug} {dataset}")
            report[name][f"{dataset}_pass@1"] = round(result["pass@1"], 4)
        print(name, report[name])

    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Отчёт: {out / 'comparison.json'}")


if __name__ == "__main__":
    main()
