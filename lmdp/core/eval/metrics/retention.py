"""Забывание: насколько хорошо более поздняя модель всё ещё предсказывает данные ранних стадий.

Проба стадии это кусок её val в токенах. Токенизатор у всех стадий один, поэтому loss сравним напрямую.
Проба лежит в запуске: dump стирается, а мерить на ней придётся и потом.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from lmdp.core.eval.metrics.nll import token_nll

WINDOW = 512  # контекст pt: все модели меряются одинаково
MAX_TOKENS = 2048  # с одного документа


def save_probe(val_dir: Path, output: Path, docs_per_language: int = 200) -> None:
    if output.exists() or not (val_dir / "data.bin").exists():
        return  # у align и rlvr в val нет обычного текста
    data = np.memmap(val_dir / "data.bin", dtype=np.int16, mode="r")
    taken: dict[str, int] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for doc in pq.read_table(val_dir / "index.parquet").to_pylist():
            language = doc["language"]
            if taken.get(language, 0) >= docs_per_language or doc["length"] < 2:
                continue
            taken[language] = taken.get(language, 0) + 1
            tokens = data[doc["start_offset"]:doc["start_offset"] + min(doc["length"], MAX_TOKENS)]
            file.write(json.dumps({"language": language, "tokens": tokens.tolist()}) + "\n")


@torch.inference_mode()
def measure_retention(model, probes: Path, device: str, skip: set[str] = frozenset()) -> dict[str, float]:
    """retention_<стадия> и retention_<стадия>_<язык>: средний loss на токен."""
    result = {}
    size = min(WINDOW, getattr(model, "context_length", WINDOW))  # не длиннее контекста модели
    was_training = model.training
    model.eval()
    for path in sorted(probes.glob("*.jsonl")):
        if f"retention_{path.stem}" in skip:
            continue
        totals: dict[str, list[float]] = {}
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line:
                continue
            doc = json.loads(line)
            ids = doc["tokens"]
            for start in range(0, len(ids) - 1, size):
                window = torch.tensor([ids[start:start + size + 1]], device=device)
                if window.size(1) < 2:
                    continue
                nll = token_nll(model(window[:, :-1]), window[:, 1:]).sum().item()
                for key in (f"retention_{path.stem}", f"retention_{path.stem}_{doc['language']}"):
                    total = totals.setdefault(key, [0.0, 0])
                    total[0] += nll
                    total[1] += window.size(1) - 1
        result |= {key: nll / count for key, (nll, count) in totals.items()}
    model.train(was_training)
    return result
