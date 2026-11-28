"""Losses for the continuous Policy and the selected Value head."""
import torch

from transformer_continuous.sampling import log_prob


def calculate_policy_loss(output: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * log_prob(output.float(), actions)).sum(dim=-1).mean()


def calculate_win_value_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (torch.tanh(output.float()) - target.reshape_as(output)).square().mean()
