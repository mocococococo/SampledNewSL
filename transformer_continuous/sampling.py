"""Spin-conditional Gaussian mixtures in coordinates before the velocity transform."""
import math

import torch
import torch.nn.functional as F

from board.constant import VX_MIN, VX_MAX, VY_MIN, VY_MAX


def distribution_parameters(output: torch.Tensor):
    k_g = (output.shape[-1] - 2) // 10
    shape = output.shape[:-1]
    spin_logits = output[..., :2]
    mixture_logits = output[..., 2:2 + 2 * k_g].reshape(*shape, 2, k_g)
    means = output[..., 2 + 2 * k_g:2 + 6 * k_g].reshape(*shape, 2, k_g, 2)
    log_stds = output[..., 2 + 6 * k_g:].reshape(*shape, 2, k_g, 2)
    return spin_logits, mixture_logits, means, log_stds


def sample_actions(output: torch.Tensor, count: int) -> torch.Tensor:
    """A single state's Policy parameters produce count independent (vx, vy, spin)."""
    spin_logits, mixture_logits, means, log_stds = distribution_parameters(output)
    spin = torch.distributions.Categorical(logits=spin_logits).sample((count,))
    component = torch.distributions.Categorical(logits=mixture_logits[spin]).sample()
    mean = means[spin, component]
    std = log_stds[spin, component].exp()
    latent = mean + std * torch.randn_like(mean)
    center = output.new_tensor([(VX_MIN + VX_MAX) / 2, (VY_MIN + VY_MAX) / 2])
    scale = output.new_tensor([(VX_MAX - VX_MIN) / 2, (VY_MAX - VY_MIN) / 2])
    velocity = center + scale * torch.tanh(latent)
    return torch.cat((velocity, spin.to(velocity.dtype).unsqueeze(-1)), dim=-1)


def log_prob(output: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Physical action density, summing all mixture components for the selected spin.

    Shapes are (B, 2+10*K_g), (B, K, 3), or a single state's (2+10*K_g), (K, 3).
    """
    single = output.ndim == 1
    if single:
        output = output.unsqueeze(0)
        actions = actions.unsqueeze(0)
    spin_logits, mixture_logits, means, log_stds = distribution_parameters(output)
    spin = actions[..., 2].long()
    batch = torch.arange(output.shape[0], device=output.device).unsqueeze(1)
    means = means[batch, spin]
    log_stds = log_stds[batch, spin]
    center = output.new_tensor([(VX_MIN + VX_MAX) / 2, (VY_MIN + VY_MAX) / 2])
    scale = output.new_tensor([(VX_MAX - VX_MIN) / 2, (VY_MAX - VY_MIN) / 2])
    normalized = (actions[..., :2] - center) / scale
    latent = torch.atanh(normalized)
    standardized = (latent.unsqueeze(-2) - means) * torch.exp(-log_stds)
    gaussian = (-0.5 * standardized.square() - log_stds - 0.5 * math.log(2 * math.pi)).sum(-1)
    log_mixture = F.log_softmax(mixture_logits, dim=-1)[batch, spin]
    density = torch.logsumexp(log_mixture + gaussian, dim=-1)
    log_spin = F.log_softmax(spin_logits, dim=-1)[batch, spin]
    log_jacobian = (torch.log(scale) + 2 * (math.log(2) - latent - F.softplus(-2 * latent))).sum(-1)
    result = log_spin + density - log_jacobian
    return result.squeeze(0) if single else result
