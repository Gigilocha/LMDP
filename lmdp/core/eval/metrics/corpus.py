"""Метрики на корпусе: perplexity по val.bin и bits/char на текстах."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from lmdp.core.eval.metrics.nll import bits_per_char, perplexity, token_nll
from lmdp.monitoring.logger import get_logger
from lmdp.monitoring.progress import progress_bar

logger = get_logger(__name__)

@torch.no_grad()
def compute_perplexity(
    model,
    val_bin_path: str | Path,
    context_length: int,
    batch_size: int = 4,
    device: str = "cuda",
    max_batches: int | None = None,
) -> dict[str, float]:
    """
    Perplexity на val.bin: общая и по каждому языку (языки берутся из index.parquet).
    """
    logger.info("Подсчет Perplexity на %s...", val_bin_path)
    
    data = np.memmap(val_bin_path, dtype=np.int16, mode="r")
    index = pq.read_table(Path(val_bin_path).with_name("index.parquet"),
                          columns=["language", "start_offset", "length"]).to_pylist()
    spans: dict[str, list[tuple[int, int]]] = {}
    for doc in index:
        spans.setdefault(doc["language"], []).append((doc["start_offset"], doc["length"]))

    was_training = model.training
    model.eval()
    losses: dict[str, tuple[float, int]] = {}
    for language, docs in sorted(spans.items()):
        # окна из документов одного языка, подряд
        limit = None if max_batches is None else max(1, max_batches // len(spans)) * batch_size * context_length
        parts, size = [], 0
        for start, length in docs:
            parts.append(data[start:start + length])
            size += length
            if limit is not None and size >= limit:
                break
        tokens = np.concatenate(parts)[:limit]
        windows = tokens[:len(tokens) // context_length * context_length].reshape(-1, context_length)

        loss_sum, count = 0.0, 0
        for i in progress_bar(range(0, len(windows), batch_size), desc=f"Perplexity {language}"):
            input_ids = torch.from_numpy(windows[i:i + batch_size].astype(np.int64)).to(device)
            logits = model(input_ids)[:, :-1]
            labels = input_ids[:, 1:]
            loss_sum += token_nll(logits, labels).sum().item()
            count += labels.numel()
        if count:
            losses[language] = (loss_sum, count)
    model.train(was_training)

    result = {f"perplexity_{lang}": perplexity(total / count) for lang, (total, count) in losses.items()}
    total, count = map(sum, zip(*losses.values())) if losses else (0.0, 0)
    result["perplexity"] = perplexity(total / count) if count else 0.0
    logger.info("  %s", ", ".join(f"{k}={v:.2f}" for k, v in result.items()))
    return result


@torch.inference_mode()
def text_bits_per_char(model, tokenizer, texts: list[dict], context: int, device: str) -> dict[str, float]:
    """texts: [{"language": ..., "text": ...}]. Подходит и своей модели, и модели с HF."""
    totals: dict[str, list[float]] = {}
    for item in progress_bar(texts, desc="bits/char"):
        start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        ids = [start] + tokenizer(item["text"], add_special_tokens=False)["input_ids"]
        nll = 0.0
        for i in range(0, len(ids) - 1, context - 1):  # длинный текст по окнам
            window = torch.tensor([ids[i:i + context]], device=device)
            output = model(window[:, :-1])
            logits = getattr(output, "logits", output)
            nll += token_nll(logits, window[:, 1:]).sum().item()
        for key in (item["language"], "all"):
            total = totals.setdefault(key, [0.0, 0])
            total[0] += nll
            total[1] += len(item["text"])
    return {f"bpc_{key}": round(bits_per_char(nll, chars), 4) for key, (nll, chars) in totals.items()}
