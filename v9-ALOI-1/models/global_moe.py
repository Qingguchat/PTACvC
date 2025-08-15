# models/global_moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class ExpertNetwork(nn.Module):
    """轻量专家：输入为拼接后的全局 token Z (B, D)，输出维 d_e。"""
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, d_e)


class GlobalMoEModule(nn.Module):
    """
    Attention Router MoE（最小可替换版）
    输入：z_views: List[Tensor(B, d_feat)]
    输出：H_glo(B, d_e), scores(B, E), expert_outs: List[(B, d_e)]
    """
    def __init__(
        self,
        num_views: int,
        view_dim: int,
        num_experts: int,
        top_k: int,
        expert_hidden_dims: List[int],
        expert_output_dim: int,
        router_tau: float = 1.0,
        router_hidden_dim: int = 256,
        attn_dropout: float = 0.0,
        expert_dropout: float = 0.0,
        use_residual: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.num_views = num_views
        self.view_dim = view_dim
        self.input_dim = num_views * view_dim
        self.num_experts = num_experts
        self.top_k = max(1, int(top_k))
        self.tau = float(router_tau)
        self.d_r = int(router_hidden_dim)
        self.d_e = int(expert_output_dim)
        self.use_residual = use_residual

        # 路由投影（token -> router space）
        self.q_proj = nn.Linear(self.input_dim, self.d_r)
        self.q_ln = nn.LayerNorm(self.d_r)

        # 专家原型（keys）
        self.expert_keys = nn.Parameter(torch.randn(self.num_experts, self.d_r))
        self.router_scale = self.d_r ** -0.5
        self.attn_drop = nn.Dropout(attn_dropout)

        # 专家网络
        self.experts = nn.ModuleList([
            ExpertNetwork(self.input_dim, expert_hidden_dims, self.d_e, dropout=expert_dropout)
            for _ in range(self.num_experts)
        ])

        # 残差直连（可选）
        if self.use_residual:
            self.residual = nn.Sequential(
                nn.Linear(self.input_dim, self.d_e),
                nn.LayerNorm(self.d_e)
            )
            self.res_scale = nn.Parameter(torch.tensor(0.3))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight); nn.init.zeros_(self.q_proj.bias)
        nn.init.normal_(self.expert_keys, mean=0.0, std=0.02)

    @torch.no_grad()
    def _topk_prune(self, scores: torch.Tensor, k: int) -> torch.Tensor:
        """Top-k 稀疏化并重归一。scores: (B,E)"""
        B, E = scores.size()
        if k >= E:
            return scores
        topk_vals, topk_idx = scores.topk(k, dim=1)
        mask = torch.zeros_like(scores)
        mask.scatter_(1, topk_idx, 1.0)
        pruned = scores * mask
        pruned = pruned / (pruned.sum(dim=1, keepdim=True) + 1e-8)
        return pruned

    def forward(self, z_views: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        # 0) 拼接为全局 token
        z_concat = torch.cat(z_views, dim=1)  # (B, V*d_feat)

        # 1) Attention Router：token -> experts
        Q = self.q_ln(self.q_proj(z_concat))                  # (B, d_r)
        logits = torch.matmul(Q, self.expert_keys.t())        # (B, E)
        logits = logits * self.router_scale
        if self.tau > 0:
            logits = logits / self.tau
        scores = F.softmax(logits, dim=-1)                    # (B, E)
        scores = self.attn_drop(scores)
        scores_sparse = self._topk_prune(scores, self.top_k)  # (B, E)

        # 2) 专家并行前向（为多样性损失保留所有专家输出）
        expert_outs = [exp(z_concat) for exp in self.experts]  # list of (B, d_e)
        stacked = torch.stack(expert_outs, dim=1)              # (B, E, d_e)

        # 3) 门控聚合
        H_glo = torch.sum(stacked * scores_sparse.unsqueeze(-1), dim=1)  # (B, d_e)

        # 4) 残差
        if self.use_residual:
            H_res = self.residual(z_concat)
            H_glo = H_glo + self.res_scale.tanh() * H_res

        return H_glo, scores_sparse, expert_outs
