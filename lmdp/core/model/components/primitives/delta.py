import torch
import torch.nn as nn
import torch.nn.functional as F
from .registry import register_primitive

"""
Заметка:

Этот модуль реализует правило дельты (delta rule) — механизм обновления
ассоциативной памяти (состояния) в линейном внимании. В отличие от
аддитивного линейного внимания (S_t = S_{t-1} + v_t k_t^T), дельта-правило
сначала «читает» старое значение по ключу k_t, а затем записывает только
разницу между целевым v_t и старым значением:

    old_val = S_{t-1} k_t
    error   = v_t - old_val
    S_t     = alpha_t * S_{t-1} + beta_t * error k_t^T

Опциональный гейт alpha_t (скаляр на голову) задаёт затухание состояния,
beta_t — силу записи. Если alpha_t = 1 и beta_t = 1, получаем классическое
дельта-правило Дельты; если alpha_t = 1 и beta_t не зависит от старого
значения — аддитивное линейное внимание.

Ключевые моменты:
- delta_read: читает значение из состояния по ключу/запросу.
- delta_update: выполняет шаг обновления состояния (с опциональным гейтом).
- delta_step: объединяет чтение и обновление для одного временного шага.
- Нормализация k обязательна: без неё дельта-обновление нестабильно,
  т.к. k_t k_t^T масштабируется нормой ключа.

Параметры:
- state: [batch, num_heads, head_dim_k, head_dim_v] — матрица памяти.
- k:     [batch, num_heads, head_dim_k] — ключ (нормализованный).
- v:     [batch, num_heads, head_dim_v] — значение.
- q:     [batch, num_heads, head_dim_k] — запрос для чтения.
- beta:  [batch, num_heads, 1] — сила записи (в (0, 1)).
- alpha: [batch, num_heads, 1] или None — затухание состояния.

Особенности реализации:
- Ожидается, что k уже нормализован (F.normalize) до вызова update.
- Состояние хранится в формате [B, H, d_k, d_v], чтение — einsum('bhij,bhi->bhj').
- Все операции векторные по batch и heads; цикл по времени — снаружи,
  в слое внимания (рекуррентная форма) или в chunk-parallel версии.

Типичные проблемы и проверки:
- Если k не нормализован, beta_t * k_t k_t^T может давать собственные
  значения > 1 и состояние «взорвётся».
- При alpha_t < 1 состояние экспоненциально затухает — это ок для
  забывания, но при слишком малых alpha информация теряется за O(1/alpha).
- Формат состояния должен быть согласован между update и read:
  если update делает S += error ⊗ k, то read должен быть S @ q,
  а не q @ S.
"""

def delta_read(
    state: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """
    Читает значение из состояния по запросу q.
    state: [B, H, d_k, d_v]
    q:     [B, H, d_k]
    возвращает [B, H, d_v]
    """
    return torch.einsum("bhij,bhi->bhj", state, q)

def delta_update(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Один шаг дельта-обновления состояния.
    state: [B, H, d_k, d_v]
    k:     [B, H, d_k]   (должен быть нормализован)
    v:     [B, H, d_v]
    beta:  [B, H, 1]     (в (0, 1))
    alpha: [B, H, 1] или None
    возвращает новое состояние [B, H, d_k, d_v]
    """
    # 1. Читаем старое значение по ключу
    old_val = torch.einsum("bhij,bhi->bhj", state, k)  # [B, H, d_v]

    # 2. Ошибка: чему нужно научиться
    error = v - old_val  # [B, H, d_v]

    # 3. Затухание (если задано)
    if alpha is not None:
        state = alpha * state  # broadcast [B, H, 1, 1] * [B, H, d_k, d_v]

    # 4. Запись разницы: error ⊗ k
    # einsum('bhi,bhj->bhij', error, k) даёт [B, H, d_v, d_k],
    # но нам нужен [B, H, d_k, d_v], поэтому k снаружи:
    state = state + beta * torch.einsum("bhi,bhj->bhij", k, error)
    #                                             ^k   ^error
    # k:     [B, H, d_k] -> i
    # error: [B, H, d_v] -> j
    # итог:  [B, H, d_k, d_v]
    return state

def delta_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Полный шаг: обновить состояние и прочитать выход по q.
    Возвращает (new_state, output).
    """
    new_state = delta_update(state, k, v, beta, alpha)
    out = delta_read(new_state, q)
    return new_state, out

@register_primitive("delta")
class DeltaRule(nn.Module):
    """
    Примитив дельта-правила как nn.Module.
    Не хранит состояние между вызовами — состояние передаётся снаружи,
    чтобы слой внимания сам управлял циклом по времени и chunking'ом.
    """
    def __init__(self, normalize_k: bool = True):
        super().__init__()
        self.normalize_k = normalize_k

    def forward(
        self,
        state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.normalize_k:
            k = F.normalize(k, dim=-1, eps=1e-6)
        return delta_step(state, q, k, v, beta, alpha)