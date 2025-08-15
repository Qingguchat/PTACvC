
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class TopKRouter(nn.Module):

    def __init__(self, input_dim, num_experts, hidden_dim, top_k, tau=1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_experts)
        )
        self.top_k = top_k
        self.tau = tau

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)                              # (B, E)
        scores = F.softmax(logits / self.tau, dim=1)       # (B, E)
        if self.top_k < scores.size(1):
            topk_vals, topk_idx = scores.topk(self.top_k, dim=1)
            mask = torch.zeros_like(scores)
            mask.scatter_(1, topk_idx, 1.0)
            scores = scores * mask
            scores = scores / (scores.sum(dim=1, keepdim=True) + 1e-8)
        return scores  # (B, E)

class ExpertNetwork(nn.Module):

    def __init__(self, input_dim, hidden_dims: List[int], output_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, output_dim)

class LocalMoEModule(nn.Module):

    def __init__(
        self,
        num_views: int,
        input_dim: int,
        num_experts: int,
        top_k: int,
        expert_hidden_dims: List[int],
        expert_output_dim: int,
        router_hidden_dim: int,
        router_tau: float = 1.0
    ):
        super(LocalMoEModule, self).__init__()
        self.num_views = num_views
        # 每视图独立 Router
        self.routers = nn.ModuleList([
            TopKRouter(input_dim, num_experts, router_hidden_dim, top_k, router_tau)
            for _ in range(num_views)
        ])
        # 每视图专家列表
        self.expert_nets = nn.ModuleList([
            nn.ModuleList([
                ExpertNetwork(input_dim, expert_hidden_dims, expert_output_dim)
                for _ in range(num_experts)
            ])
            for _ in range(num_views)
        ])

    def forward(self, z_views: List[torch.Tensor]):

        H_vs: List[torch.Tensor] = []
        scores_list: List[torch.Tensor] = []
        expert_outs_list: List[List[torch.Tensor]] = []

        for v, z in enumerate(z_views):
            # 路由得到门控权重
            scores = self.routers[v](z)  # (B, E)
            # 专家并行计算
            expert_outs = [exp(z) for exp in self.expert_nets[v]]  # list of (B, d_e)
            stacked = torch.stack(expert_outs, dim=1)              # (B, E, d_e)
            # 加权融合
            H_v = torch.sum(stacked * scores.unsqueeze(-1), dim=1)  # (B, d_e)

            H_vs.append(H_v)
            scores_list.append(scores)
            expert_outs_list.append(expert_outs)

        return H_vs, scores_list, expert_outs_list
