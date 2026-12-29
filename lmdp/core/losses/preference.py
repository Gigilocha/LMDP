"""Loss по парам. policy_diff и ref_diff: logp(chosen) - logp(rejected), по числу на пару."""
import torch
import torch.nn.functional as F


def dpo(policy_diff: torch.Tensor, ref_diff: torch.Tensor, beta: float) -> torch.Tensor:
    return -F.logsigmoid(beta * (policy_diff - ref_diff)).mean()


def ipo(policy_diff: torch.Tensor, ref_diff: torch.Tensor, beta: float) -> torch.Tensor:
    """IPO: тянет разницу к конечной цели 1/(2*beta), а не в бесконечность."""
    return ((policy_diff - ref_diff - 1 / (2 * beta)) ** 2).mean()
