"""Тексты из val для сравнения моделей: сохраняются в запуск, потому что dump стирается."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def save_eval_texts(val_dir: Path, tokenizer, output: Path, docs_per_language: int = 100,
                    max_chars: int = 1000) -> None:
    if output.exists():
        return
    data = np.memmap(val_dir / "data.bin", dtype=np.int16, mode="r")
    index = pq.read_table(val_dir / "index.parquet").to_pylist()
    taken: dict[str, int] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for doc in index:
            language = doc["language"]
            if taken.get(language, 0) >= docs_per_language:
                continue
            tokens = data[doc["start_offset"]:doc["start_offset"] + min(doc["length"], max_chars)]
            text = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)[:max_chars]
            if len(text) < 200:
                continue
            taken[language] = taken.get(language, 0) + 1
            file.write(json.dumps({"language": language, "text": text}, ensure_ascii=False) + "\n")


def read_eval_texts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
