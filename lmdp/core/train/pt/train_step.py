import torch
import torch.nn as nn

from lmdp.core.losses.language import cross_entropy


"""
Заметка:
    Один микро-шаг обучения для PT.
         
    Args:
        model: модель (Transformer)
        batch: словарь с ключами:
            - input_ids: [batch, seq_len]
            - labels: [batch, seq_len] — уже сдвинуты и замаскированы
            - document_ids: [batch, seq_len] — для FlexAttention
        grad_accum_steps: для масштабирования loss перед backward
         
    Returns:
        (loss, metrics) — loss для логирования, metrics для мониторинга
"""


def train_step(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    grad_accum_steps: int = 1,
    loss_fn=cross_entropy,
) -> tuple[float, dict[str, float]]:
    
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    document_ids = batch["document_ids"]
    
    device_type = "cuda" if input_ids.is_cuda else "cpu"
    
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
        # Forward — модель сама строит block-diagonal маску из document_ids
        logits = model(input_ids=input_ids, document_ids=document_ids)
        
        # Вычисляем loss
        loss = loss_fn(logits, labels)
    
    # Backward — делим на grad_accum_steps для усреднения градиентов
    (loss / grad_accum_steps).backward()
    
    # Считаем количество токенов (не считая masked)
    num_tokens = (labels != -100).sum().item()
    
    # Метрики для мониторинга
    metrics = {
        "tokens": num_tokens,
        "samples": input_ids.size(0),
    }
    
    return loss.item(), metrics