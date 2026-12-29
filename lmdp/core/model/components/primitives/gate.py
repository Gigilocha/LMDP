import torch
import torch.nn as nn
import torch.nn.functional as F
from .registry import register_primitive

"""
Заметка:

Этот модуль реализует гейтинг (gating) — механизм, который управляет тем,
сколько информации сохранить, пропустить или забыть. В линейном внимании
гейты используются в двух ролях:

1. Скалярный гейт на голову (alpha, beta):
   - beta_t — сила записи в состояние (обычно sigmoid, в (0, 1));
   - alpha_t — затухание состояния (sigmoid или exp(-softplus(...)),
     чтобы гарантировать (0, 1] и плавное забывание).
   Форма: [B, T, H] -> на шаге t берётся [B, H, 1].

2. Поэлементный гейт (GLU / SwiGLU) для MLP:
   - y = x * act(gate(x)), где act — sigmoid или silu.
   Форма: [B, T, D] -> [B, T, D].

Ключевые моменты:
- gate_sigmoid: сигмоида от проекции, значения в (0, 1).
- gate_exp: exp(-softplus(g)) — гарантирует (0, 1], плавное затухание,
  численно стабильнее, чем exp(g) при больших g.
- gate_silu: SiLU (Swish) для SwiGLU-гейтов в MLP.
- apply_scalar_gate: broadcast скалярного гейта [B, H, 1] на тензор
  [B, H, d_k, d_v] или [B, H, d_v].
- apply_elementwise_gate: поэлементное умножение x * gate.

Параметры:
- mode: "sigmoid" | "exp" | "silu" — тип активации гейта.
- proj: nn.Linear, проецирующий вход в нужное число гейтов
  (n_heads для скалярного, d_model для поэлементного).

Особенности реализации:
- Для alpha в Gated DeltaNet рекомендуется режим "exp":
  alpha = exp(-softplus(g)) ∈ (0, 1], что даёт монотонное затухание
  и не «залипает» в 0/1 так резко, как sigmoid.
- Для beta рекомендуется "sigmoid": сила записи должна быть в (0, 1)
  и не обязана монотонно убывать.
- Для MLP-гейтов (SwiGLU) используется "silu" в комбинации с
  отдельной линейной проекцией (в компоненте MLP, не здесь).

Типичные проблемы и проверки:
- exp(g) без ограничения может дать > 1 и «взорвать» состояние —
  поэтому используется exp(-softplus(g)) или sigmoid.
- Форма гейта должна совпадать с осями, по которым он применяется:
  [B, H, 1, 1] для состояния [B, H, d_k, d_v], [B, H, 1] для [B, H, d_v].
- При chunk-parallel реализации гейт alpha должен накапливаться
  (произведение по чанку), а не применяться пошагово — это ответственность
  слоя внимания, не примитива.
"""

def gate_sigmoid(g: torch.Tensor) -> torch.Tensor:
    """Сигмоидный гейт: значения в (0, 1)."""
    return torch.sigmoid(g)

def gate_exp(g: torch.Tensor) -> torch.Tensor:
    """
    Экспоненциальный гейт затухания: exp(-softplus(g)) ∈ (0, 1].
    Численно стабильнее, чем exp(g), и гарантирует затухание.
    """
    return torch.exp(-F.softplus(g))

def gate_silu(g: torch.Tensor) -> torch.Tensor:
    """SiLU (Swish) для SwiGLU-гейтов в MLP."""
    return F.silu(g)


GATE_FNS = {
    "sigmoid": gate_sigmoid,
    "exp": gate_exp,
    "silu": gate_silu,
}

def apply_scalar_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """
    Применяет скалярный гейт на голову к тензору.
    x:    [B, H, ...]  (например, [B, H, d_v] или [B, H, d_k, d_v])
    gate: [B, H, 1] или [B, H, 1, 1] — broadcasting по хвостовым осям.
    """
    return x * gate

def apply_elementwise_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """
    Поэлементный гейт для MLP: x * gate, формы совпадают.
    """
    return x * gate

@register_primitive("gate")
class Gate(nn.Module):
    """
    Примитив гейта как nn.Module.
    Хранит только проекцию в нужное число гейтов и режим активации.
    Применение (broadcast / поэлементное) — через чистые функции выше,
    чтобы слой внимания или MLP сами решали, к чему и как применять.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        mode: str = "sigmoid",
        bias: bool = True,
    ):
        super().__init__()
        if mode not in GATE_FNS:
            raise ValueError(f"Unknown gate mode: {mode}")
        self.mode = mode
        self.proj = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, in_features]
        возвращает гейт [B, T, out_features] после активации.
        """
        g = self.proj(x)
        return GATE_FNS[self.mode](g)