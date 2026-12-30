"""Тексты, которых нет ни в одной стадии обучения: сравнение без подыгрывания своей модели."""
import json
from pathlib import Path

from lmdp.core.eval.metrics import text_bits_per_char
from lmdp.monitoring.logger import get_logger

logger = get_logger(__name__)

# язык -> (датасет, как достать текст). Википедия не годится: на ней учится mid
SOURCES = {
    "code": [({"path": "openai/openai_humaneval", "split": "test"},
              lambda row: row["prompt"] + row["canonical_solution"]),
             ({"path": "google-research-datasets/mbpp", "name": "sanitized", "split": "test"},
              lambda row: row["code"])],
    "ru": [({"path": "IlyaGusev/gazeta", "revision": "refs/convert/parquet", "split": "test"},
            lambda row: row["text"])],
    "en": [({"path": "abisee/cnn_dailymail", "name": "3.0.0", "split": "test"},
            lambda row: row["article"])],
}


# набор -> (минимум символов в тексте, сколько брать из него, текстов с источника, языки)
SETS = {
    "holdout": (1, 1000, 200, ("code", "ru", "en")),
    "long": (3000, 4000, 100, ("ru", "en")),  # длинные документы: виден ли толк от длинного контекста
}


def build_texts(folder: Path, name: str) -> list[dict]:
    """Набор собирается один раз и лежит рядом с экспериментами: все модели меряются на одном."""
    from datasets import load_dataset

    output = folder / f"{name}.jsonl"
    if output.exists():
        return [json.loads(line) for line in output.read_text(encoding="utf-8").split("\n") if line]
    min_chars, max_chars, count, languages = SETS[name]
    items, complete = [], True
    for language in languages:
        for source, get_text in SOURCES[language]:
            try:
                taken = 0
                for row in load_dataset(**source, streaming=True):
                    text = get_text(row)[:max_chars].strip()
                    if len(text) < min_chars:
                        continue
                    items.append({"language": language, "text": text})
                    taken += 1
                    if taken >= count:
                        break
            except Exception as error:
                complete = False
                logger.warning("Не загрузился %s: %s", source["path"], error)
    if complete:  # неполный набор не сохраняем, чтобы в следующий раз повторить
        folder.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    return items


def measure_holdout(model, tokenizer, context: int, device: str, folder: Path) -> dict[str, float]:
    """holdout_bpc_* и long_bpc_*: бит на символ на текстах, которых нет в обучении."""
    result = {}
    for name in SETS:
        texts = build_texts(folder, name)
        if texts:
            values = text_bits_per_char(model, tokenizer, texts, context, device)
            result |= {f"{name}_{key}": value for key, value in values.items()}
    return result
