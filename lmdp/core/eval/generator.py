"""Функция prompt -> продолжение для своей модели, без случайности (для бенчмарков)."""
from typing import Callable

from lmdp.core.generate.engine import generate_text
from lmdp.settings.configs.generate import GenerateConfig


def greedy_generator(model, tokenizer, device: str, max_new_tokens: int) -> Callable[[str], str]:
    config = GenerateConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens)

    def generate(prompt: str) -> str:
        # при обучении каждый документ начинается с bos
        return generate_text(model, tokenizer, tokenizer.bos_token + prompt, config, device=device).text

    return generate
