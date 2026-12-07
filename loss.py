from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


EPSILON = 1e-9


def reconstruction_loss(inputs: Sequence[torch.Tensor], reconstructions: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(inputs) != len(reconstructions):
        raise ValueError("inputs and reconstructions must have the same number of views")
    total = inputs[0].new_tensor(0.0)
    for original, reconstructed in zip(inputs, reconstructions):
        total = total + F.mse_loss(reconstructed, original)
    return total / len(inputs)


def guidance_loss(
    refined_latents: Sequence[torch.Tensor],
    quality_prompt: torch.Tensor,
    local_prompts: Sequence[torch.Tensor],
    local_weight: float = 0.2,
    anchor_index: int | None = None,
) -> torch.Tensor:
    prompt = F.normalize(quality_prompt.detach(), dim=1)
    total = quality_prompt.new_tensor(0.0)
    count = 0
    for view_index, (refined_latent, local_prompt) in enumerate(zip(refined_latents, local_prompts)):
        if anchor_index is not None and view_index == anchor_index:
            continue
        consensus_term = 1.0 - F.cosine_similarity(F.normalize(refined_latent, dim=1), prompt, dim=1)
        local_term = 1.0 - F.cosine_similarity(F.normalize(refined_latent, dim=1), F.normalize(local_prompt.detach(), dim=1), dim=1)
        total = total + consensus_term.mean() + local_weight * local_term.mean()
        count += 1
    return total / max(count, 1)


def _cdist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xy_t = x @ y.t()
    x2 = torch.sum(x ** 2, dim=1, keepdim=True)
    y2 = torch.sum(y ** 2, dim=1, keepdim=True)
    return x2 - 2 * xy_t + y2.t()


def _kernel_from_distance(distance: torch.Tensor, rel_sigma: float) -> torch.Tensor:
    distance = F.relu(distance)
    sigma2 = rel_sigma * torch.median(distance.detach())
    sigma2 = torch.where(sigma2 < distance.new_tensor(EPSILON), distance.new_tensor(EPSILON), sigma2)
    return torch.exp(-distance / (2.0 * sigma2))


def _triu(matrix: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.triu(matrix, diagonal=1))


def _atleast_epsilon(x: torch.Tensor, eps: float = EPSILON) -> torch.Tensor:
    return torch.where(x < eps, x.new_tensor(eps), x)


def _d_cs(assignments: torch.Tensor, kernel_matrix: torch.Tensor, num_clusters: int) -> torch.Tensor:
    numerator = assignments.t() @ kernel_matrix @ assignments
    denominator = torch.unsqueeze(torch.diagonal(numerator), -1) @ torch.unsqueeze(torch.diagonal(numerator), 0)
    numerator = _atleast_epsilon(numerator)
    denominator = _atleast_epsilon(denominator, eps=EPSILON ** 2)
    return 2.0 / (num_clusters * (num_clusters - 1)) * _triu(numerator / torch.sqrt(denominator))


def cluster_loss(
    fused_assignment: torch.Tensor,
    hidden_feature: torch.Tensor,
    rel_sigma: float = 0.15,
) -> torch.Tensor:
    num_clusters = fused_assignment.shape[1]
    batch_size = fused_assignment.shape[0]
    hidden_kernel = _kernel_from_distance(_cdist(hidden_feature, hidden_feature), rel_sigma=rel_sigma)

    ddc1 = _d_cs(fused_assignment, hidden_kernel, num_clusters)
    ddc2 = 2.0 / (batch_size * (batch_size - 1)) * _triu(fused_assignment @ fused_assignment.t())
    eye = torch.eye(num_clusters, device=fused_assignment.device)
    relaxed = torch.exp(-_cdist(fused_assignment, eye))
    ddc3 = _d_cs(relaxed, hidden_kernel, num_clusters)
    return ddc1 + ddc2 + ddc3
