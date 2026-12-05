from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    dims = [input_dim, *hidden_dims, output_dim]
    layers: List[nn.Module] = []
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ViewBranch(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        encoder_hidden_dims: Sequence[int],
        gate_hidden_dim: int,
        use_vector_prompt: bool = True,
    ) -> None:
        super().__init__()
        self.use_vector_prompt = bool(use_vector_prompt)
        decoder_hidden_dims = list(reversed(encoder_hidden_dims))
        self.encoder = build_mlp(input_dim, encoder_hidden_dims, latent_dim)
        self.prompt_net = build_mlp(latent_dim, [encoder_hidden_dims[0]], latent_dim) if self.use_vector_prompt else None
        self.gate_net = build_mlp(latent_dim * 2, [gate_hidden_dim], 1) if self.use_vector_prompt else None
        self.decoder = build_mlp(latent_dim, decoder_hidden_dims, input_dim)
        if self.gate_net is not None:
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.constant_(self.gate_net[-1].bias, -1.0)


class PromptGuidedMVC(nn.Module):
    def __init__(
        self,
        input_dims: Sequence[int],
        num_clusters: int,
        latent_dim: int = 256,
        encoder_hidden_dims: Sequence[int] = (500, 500, 2000),
        gate_hidden_dim: int = 256,
        cluster_hidden_dim: int = 100,
        use_cluster_bn: bool = True,
        anchor_view: int | None = None,
        use_vector_prompt: bool = True,
        use_cluster_head: bool = True,
    ) -> None:
        super().__init__()
        self.input_dims = list(input_dims)
        self.num_clusters = int(num_clusters)
        self.latent_dim = int(latent_dim)
        self.use_vector_prompt = bool(use_vector_prompt)
        self.use_cluster_head = bool(use_cluster_head)
        self.anchor_view = int(anchor_view) if anchor_view is not None else max(
            range(len(self.input_dims)),
            key=lambda index: self.input_dims[index],
        )

        self.view_branches = nn.ModuleList(
            [
                ViewBranch(
                    input_dim=input_dim,
                    latent_dim=latent_dim,
                    encoder_hidden_dims=encoder_hidden_dims,
                    gate_hidden_dim=gate_hidden_dim,
                    use_vector_prompt=self.use_vector_prompt,
                )
                for input_dim in input_dims
            ]
        )

        fusion_dim = latent_dim * (len(input_dims) - 1) + input_dims[self.anchor_view]
        if self.use_cluster_head:
            cluster_layers: List[nn.Module] = [nn.Linear(fusion_dim, cluster_hidden_dim), nn.ReLU()]
            if use_cluster_bn:
                cluster_layers.append(nn.BatchNorm1d(cluster_hidden_dim))
            self.cluster_hidden = nn.Sequential(*cluster_layers)
            self.cluster_output = nn.Sequential(
                nn.Linear(cluster_hidden_dim, self.num_clusters),
                nn.Softmax(dim=1),
            )
        else:
            self.cluster_hidden = None
            self.cluster_output = None

    def forward(self, views: Sequence[torch.Tensor]) -> dict:
        if len(views) != len(self.view_branches):
            raise ValueError("number of views does not match the model configuration")

        raw_latents: List[torch.Tensor] = []
        local_prompts: List[torch.Tensor] = []

        for view_tensor, branch in zip(views, self.view_branches):
            raw_latent = branch.encoder(view_tensor)
            if self.use_vector_prompt:
                if branch.prompt_net is None:
                    raise RuntimeError("vector prompt mode is enabled but the branch has no prompt network")
                local_prompt = branch.prompt_net(raw_latent)
            else:
                local_prompt = torch.zeros_like(raw_latent)
            raw_latents.append(raw_latent)
            local_prompts.append(local_prompt)

        quality_prompt = raw_latents[self.anchor_view].detach()

        refined_latents: List[torch.Tensor] = []
        reconstructions: List[torch.Tensor] = []
        gates: List[torch.Tensor] = []
        for view_index, (raw_latent, local_prompt, branch) in enumerate(zip(raw_latents, local_prompts, self.view_branches)):
            if view_index == self.anchor_view or not self.use_vector_prompt:
                gate = raw_latent.new_zeros((raw_latent.shape[0], 1))
                refined_latent = raw_latent
            else:
                if branch.gate_net is None:
                    raise RuntimeError("vector prompt mode is enabled but the branch has no gate network")
                guide_target = 0.5 * (local_prompt + quality_prompt)
                gate = torch.sigmoid(branch.gate_net(torch.cat([raw_latent, quality_prompt], dim=1)))
                refined_latent = raw_latent + gate * (guide_target - raw_latent)
            reconstruction = branch.decoder(refined_latent)
            refined_latents.append(refined_latent)
            reconstructions.append(reconstruction)
            gates.append(gate)

        fused_feature = torch.cat(
            [views[self.anchor_view], *[refined_latent for idx, refined_latent in enumerate(refined_latents) if idx != self.anchor_view]],
            dim=1,
        )
        if self.use_cluster_head:
            if self.cluster_hidden is None or self.cluster_output is None:
                raise RuntimeError("cluster head mode is enabled but cluster modules are missing")
            hidden_feature = self.cluster_hidden(fused_feature)
            fused_assignment = self.cluster_output(hidden_feature)
        else:
            hidden_feature = fused_feature
            fused_assignment = None

        return {
            "raw_latents": raw_latents,
            "local_prompts": local_prompts,
            "quality_prompt": quality_prompt,
            "refined_latents": refined_latents,
            "reconstructions": reconstructions,
            "gates": gates,
            "fused_feature": fused_feature,
            "hidden_feature": hidden_feature,
            "fused_assignment": fused_assignment,
        }
