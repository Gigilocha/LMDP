"""Генерация по списку промптов: python -m scripts.eval.human_check --stage pt"""
import argparse
from pathlib import Path

from lmdp.core.generate.engine import generate_text
from lmdp.settings.paths import ALL_STAGES
from scripts.eval.common import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=ALL_STAGES, default="pt")
    parser.add_argument("--prompts-file", type=Path, help="txt, по одному промпту на строку")
    parser.add_argument("--prompt", default="Москва — это")
    args = parser.parse_args()
    if args.prompts_file:
        lines = args.prompts_file.read_text(encoding="utf-8").splitlines()
        prompts = [line.strip() for line in lines if line.strip()]
    else:
        prompts = [args.prompt]
    model, tokenizer, config, device = load(args.stage)
    for prompt in prompts:
        result = generate_text(model=model, tokenizer=tokenizer, prompt=prompt, gen_config=config, device=device)
        print("=" * 50, prompt, "-" * 50, result.text, sep="\n")


if __name__ == "__main__":
    main()
