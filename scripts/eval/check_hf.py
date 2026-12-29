"""Что модель с HF пишет на самом деле. Работает на CPU, обучению не мешает.

python -m scripts.eval.check_hf
"""
import sys

from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = 'def add(a: int, b: int) -> int:\n    """Return the sum of a and b.\n    >>> add(1, 2)\n    3\n    """\n'


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).eval()
    # с переносом в конце и без: проверяем, в нём ли дело
    for label, prompt in (("как в бенчмарке", PROMPT), ("без последнего переноса", PROMPT.rstrip("\n"))):
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
        new = output[0, inputs["input_ids"].shape[1]:]
        print(f"--- {label}")
        print("токены:", new[:12].tolist(), "| eos:", tokenizer.eos_token_id)
        print("текст:", repr(tokenizer.decode(new)))
    print("тип весов:", next(model.parameters()).dtype)


if __name__ == "__main__":
    main()
