"""Чем учим. Метрики (чем меряем) лежат отдельно в core/eval/metrics и от выбора loss не зависят."""
from typing import Callable

from lmdp.core.losses.language import cross_entropy, label_smoothing
from lmdp.core.losses.preference import dpo, ipo
from lmdp.core.losses.reinforce import grpo

LOSSES: dict[str, dict[str, Callable]] = {
    "language": {"cross_entropy": cross_entropy, "label_smoothing": label_smoothing},  # pt, mid, sft
    "preference": {"dpo": dpo, "ipo": ipo},                                            # align
    "reinforce": {"grpo": grpo},                                                       # rlvr
}
STAGE_KIND = {"pt": "language", "mid": "language", "sft": "language", "align": "preference", "rlvr": "reinforce"}


def build_loss(stage: str, name: str | None = None, params: dict | None = None) -> Callable:
    """name=None берёт первый loss этого вида."""
    available = LOSSES[STAGE_KIND[stage]]
    name = name or next(iter(available))
    if name not in available:
        raise ValueError(f"Для стадии {stage} нет loss '{name}'. Есть: {list(available)}")
    function = available[name]
    return lambda *args: function(*args, **(params or {}))
