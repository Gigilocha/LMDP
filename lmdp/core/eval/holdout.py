"""Тексты, которых нет ни в одной стадии обучения: сравнение без подыгрывания своей модели."""
import json
from pathlib import Path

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


def build_holdout(output: Path, texts_per_source: int = 200, max_chars: int = 1000) -> list[dict]:
    from datasets import load_dataset

    if output.exists():
        return [json.loads(line) for line in output.read_text(encoding="utf-8").split("\n") if line]
    items, complete = [], True
    for language, sources in SOURCES.items():
        for source, get_text in sources:
            try:
                taken = 0
                for row in load_dataset(**source, streaming=True):
                    text = get_text(row)[:max_chars].strip()
                    if not text:
                        continue
                    items.append({"language": language, "text": text})
                    taken += 1
                    if taken >= texts_per_source:
                        break
            except Exception as error:
                complete = False
                logger.warning("Не загрузился %s: %s", source["path"], error)
    if complete:  # неполный набор не сохраняем, чтобы в следующий раз повторить
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    return items
