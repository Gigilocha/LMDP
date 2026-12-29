"""Скачки loss и градиента: записываем, на каких документах они случились."""
import json
import statistics
from collections import deque
from pathlib import Path
from typing import Callable

MIN_HISTORY = 50


class AnomalyLog:
    def __init__(self, path: Path, describe: Callable[[int], dict], warmup_steps: int,
                 history: int = 200, loss_sigmas: float = 4.0, grad_factor: float = 5.0):
        self.path = path
        self.describe = describe  # номер окна -> какие в нём документы
        self.warmup_steps = warmup_steps
        self.losses: deque[float] = deque(maxlen=history)
        self.grads: deque[float] = deque(maxlen=history)
        self.loss_sigmas = loss_sigmas
        self.grad_factor = grad_factor

    def check(self, step: int, loss: float, grad_norm: float, windows: list[int]) -> str | None:
        reason = None
        if step > self.warmup_steps and len(self.losses) >= MIN_HISTORY:
            mean, spread = statistics.fmean(self.losses), statistics.pstdev(self.losses)
            if loss != loss or loss > mean + max(self.loss_sigmas * spread, 0.1):
                reason = f"loss {loss:.3f} при среднем {mean:.3f}"
            elif grad_norm != grad_norm or grad_norm > self.grad_factor * statistics.median(self.grads):
                reason = f"grad_norm {grad_norm:.2f} при медиане {statistics.median(self.grads):.2f}"
        self.losses.append(loss)
        self.grads.append(grad_norm)

        if reason:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            record = {"step": step, "reason": reason, "loss": loss, "grad_norm": grad_norm,
                      "windows": [self.describe(i) for i in windows]}
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return reason
