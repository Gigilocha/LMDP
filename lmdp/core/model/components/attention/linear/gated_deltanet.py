import torch
import torch.nn as nn
import torch.nn.functional as F

from ...primitives.delta import DeltaRule
from ...primitives.gate import Gate
from ..registry import register_attention


@register_attention("linear")
class GatedDeltaNetAttention(nn.Module):
    """
    Gated DeltaNet Attention (линейное внимание с дельта-правилом и гейтом).

    Идея:
        - Вместо softmax-внимания поддерживаем матрицу состояния
          S ∈ R^{B × H × d_k × d_v}, которая обновляется рекуррентно.
        - На каждом шаге t:
            1. beta_t = sigmoid(proj_beta(x_t))  — сила записи
            2. alpha_t = exp(-softplus(proj_alpha(x_t))) — затухание
            3. state, o_t = delta_step(state, q_t, k_t, v_t, beta_t, alpha_t)
        - Сложность O(T · d^2) вместо O(T^2 · d) у MHA.
        - Causal-маска возникает автоматически: шаг t видит только ≤ t.

    Параметры:
        - hidden_size: C — размер эмбеддинга.
        - head_dim: d — размер одной головы.
        - num_heads: H — число голов.
        - q_norm, k_norm: QK-Norm (опционально, как в GQA).
        - rope: RoPE (опционально, применяется к Q и K).
        - delta: примитив дельта-правила (по умолчанию DeltaRule()).
        - alpha_gate, beta_gate: примитивы гейтов; если не переданы,
          создаются автоматически: beta — sigmoid, alpha — exp.

    Особенности:
        - Вход x: (B, T, C). Внутри — (B, H, T, d) как в GQA,
          но цикл идёт по оси T, а state имеет форму (B, H, d_k, d_v).
        - Выход: (B, T, C) после output_layer.
        - block_mask не поддерживается: causal-маска неявная.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        q_norm: nn.Module | None = None,
        k_norm: nn.Module | None = None,
        rope: nn.Module | None = None,
        delta: nn.Module | None = None,
        alpha_gate: nn.Module | None = None,
        beta_gate: nn.Module | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads

        # --- Проекции (как в GQA, но без KV-групп: у каждой головы своё K/V) ---
        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # --- Нормализации ---
        self.q_norm = q_norm if q_norm is not None else nn.Identity()
        self.k_norm = k_norm if k_norm is not None else nn.Identity()

        # --- RoPE ---
        self.rope = rope

        # --- Примитивы ---
        self.delta = delta if delta is not None else DeltaRule()
        self.beta_gate = (
            beta_gate if beta_gate is not None
            else Gate(hidden_size, num_heads, mode="sigmoid")
        )
        self.alpha_gate = (
            alpha_gate if alpha_gate is not None
            else Gate(hidden_size, num_heads, mode="exp")
        )

    def forward(
        self,
        x: torch.Tensor,
        block_mask=None,
    ) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape
        H = self.num_heads
        d = self.head_dim

        if block_mask is not None:
            raise NotImplementedError(
                "GatedDeltaNetAttention does not support block_mask; "
                "causality is implicit in the recurrence."
            )

        # --- 1. Проекции + разбиение на головы ---
        # (B, T, H, d) -> (B, H, T, d)
        q = self.q_layer(x).view(B, T, H, d).transpose(1, 2)
        k = self.k_layer(x).view(B, T, H, d).transpose(1, 2)
        v = self.v_layer(x).view(B, T, H, d).transpose(1, 2)

        # --- 2. Нормализация (до RoPE) ---
        q = self.q_norm(q)
        k = self.k_norm(k)

        # --- 3. RoPE (только Q и K) ---
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        q, k = q.to(v.dtype), k.to(v.dtype)

        # --- 4. Гейты ---
        # Gate возвращает (B, T, H) -> transpose в (B, H, T)
        beta = self.beta_gate(x).transpose(1, 2)   # (B, H, T)
        alpha = self.alpha_gate(x).transpose(1, 2) # (B, H, T)

        # --- 5. Рекуррентный проход ---
        # Состояние: (B, H, d_k, d_v). Здесь d_k == d_v == d.
        state = torch.zeros(
            B, H, d, d,
            device=x.device, dtype=v.dtype,
        )

        outputs = []
        for t in range(T):
            q_t = q[:, :, t, :]        # (B, H, d)
            k_t = k[:, :, t, :]        # (B, H, d)
            v_t = v[:, :, t, :]        # (B, H, d)
            beta_t = beta[:, :, t].unsqueeze(-1)   # (B, H, 1)
            alpha_t = alpha[:, :, t].unsqueeze(-1) # (B, H, 1)

            state, o_t = self.delta(
                state, q_t, k_t, v_t, beta_t, alpha_t
            )
            outputs.append(o_t)

        attn_output = torch.stack(outputs, dim=2)  # (B, H, T, d)

        # --- 6. Склейка голов и выход ---
        # (B, H, T, d) -> (B, T, H, d) -> (B, T, H*d)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, H * d)
        return self.output_layer(attn_output)