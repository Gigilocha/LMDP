"""Чат с моделью: python -m scripts.eval.chat --stage sft"""
from lmdp.core.generate.engine import generate_text
from scripts.eval.common import load, run_parser


def main() -> None:
    model, tokenizer, config, device = load(run_parser("sft").parse_args())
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
