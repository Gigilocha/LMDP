"""Тексты, которых нет ни в одной стадии обучения: сравнение без подыгрывания своей модели."""
import json
from pathlib import Path

from lmdp.core.eval.metrics import text_bits_per_char
from lmdp.monitoring.logger import get_logger
from lmdp.settings.configs.comparison import Holdout, Source

logger = get_logger(__name__)

def _dataset(source: Source) -> dict:
    args = {"path": source.path, "name": source.name, "split": source.split, "revision": source.revision}
    return {key: value for key, value in args.items() if value is not None}


def build_texts(folder: Path, name: str, holdout: Holdout) -> list[dict]:
    """Набор собирается один раз и лежит в кэше: все модели меряются на одном."""
    from datasets import load_dataset

    output = folder / holdout.id / f"{name}.jsonl"
    if output.exists():
        return [json.loads(line) for line in output.read_text(encoding="utf-8").split("\n") if line]
    cut = holdout.sets[name]
    items, complete = [], True
    for source in holdout.sources:
        if source.language not in cut.languages:
            continue
        try:
            taken = 0
            for row in load_dataset(**_dataset(source), streaming=True):
                text = "".join(str(row[field]) for field in source.fields)[:cut.max_chars].strip()
                if len(text) < cut.min_chars:
                    continue
                items.append({"language": source.language, "text": text})
                taken += 1
                if taken >= cut.per_source:
                    break
        except Exception as error:
            complete = False
            logger.warning("Не загрузился %s: %s", source.path, error)
    if complete:  # неполный набор не сохраняем, чтобы в следующий раз повторить
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    return items


def measure_holdout(model, tokenizer, context: int, device: str, folder: Path,
                    holdout: Holdout) -> dict:
    """<набор>_bpc_<язык>: бит на символ на текстах, которых нет в обучении."""
    result = {"holdout_id": holdout.id}
    for name in holdout.sets:
        texts = build_texts(folder, name, holdout)
        if texts:
            values = text_bits_per_char(model, tokenizer, texts, context, device)
            result |= {f"{name}_{key}": value for key, value in values.items()}
    return result
