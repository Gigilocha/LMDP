"""Loss по наградам."""
import torch


def grpo(mean_logprob: torch.Tensor, drift: torch.Tensor, rewards: torch.Tensor, beta: float) -> torch.Tensor:
    """Преимущество внутри группы ответов плюс KL-штраф за уход от замороженной модели."""
    spread = rewards.std()
    advantage = (rewards - rewards.mean()) / spread if spread > 0 else torch.zeros_like(rewards)
    return -(advantage * mean_logprob).mean() + beta * (drift.detach() * mean_logprob).mean()
