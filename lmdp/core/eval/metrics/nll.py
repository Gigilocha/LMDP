"""Основа всех метрик языковой модели: отрицательный log-правдоподобия и его шкалы."""
import math

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def token_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """NLL каждого токена [B, T]; на позициях -100 стоит 0."""
    flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                           ignore_index=IGNORE_INDEX, reduction="none")
    return flat.reshape(labels.shape)


def perplexity(loss: float) -> float:
    return math.exp(min(loss, 50.0))


def bits_per_char(nll_sum: float, chars: int) -> float:
    """Сравнима между разными токенизаторами, в отличие от perplexity."""
    return nll_sum / math.log(2) / chars
