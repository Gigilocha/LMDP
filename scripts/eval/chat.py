"""Чат с моделью: python -m scripts.eval.chat --stage sft"""
import argparse

from lmdp.core.generate.engine import generate_text
from lmdp.settings.paths import ALL_STAGES
from scripts.eval.common import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=ALL_STAGES, default="sft")
    model, tokenizer, config, device = load(parser.parse_args().stage)
    print("Введите 'exit' или 'quit' для выхода.")
    while True:
        try:
            text = input("Вы: ")
        except (KeyboardInterrupt, EOFError):
            break
        if text.lower() in ("exit", "quit"):
            break
        prompt = f"<|user_start|>\n{text}\n<|assistant_start|>\n"
        result = generate_text(model=model, tokenizer=tokenizer, prompt=prompt, gen_config=config, device=device)
        print("Ассистент:", result.text)


if __name__ == "__main__":
    main()
