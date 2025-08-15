
import torch
import torch.nn.functional as F
from typing import List

def _diversity_loss(expert_outputs: torch.Tensor) -> torch.Tensor:

    # B: batch size, E: num_experts, d: output_dim
    # 对每个专家在 batch 上取平均表示
    m = expert_outputs.mean(dim=0)         # (E, d)
    m_norm = F.normalize(m, dim=1)         # (E, d)
    # 计算专家间余弦相似度矩阵
    sim = torch.matmul(m_norm, m_norm.T)   # (E, E)
    E = sim.size(0)
    # 去除对角线，计算非对角元素的平均值
    off_diag_mask = ~torch.eye(E, dtype=torch.bool, device=sim.device)
    off_diag_sim = sim[off_diag_mask]
    # 多样性损失为负的平均非对角相似度（越小越多样）
    loss = 1 - off_diag_sim.mean()
    return loss

def local_diversity_loss(
    local_expert_outputs: List[List[torch.Tensor]]
) -> torch.Tensor:

    losses = []
    for expert_list in local_expert_outputs:
        # expert_list: list of (B, d_e)
        stacked = torch.stack(expert_list, dim=1)  # (B, E, d_e)
        losses.append(_diversity_loss(stacked))
    # 平均各视图
    return torch.stack(losses).mean()

def global_diversity_loss(
    global_expert_outputs: List[torch.Tensor]
) -> torch.Tensor:

    # 堆叠所有专家输出
    stacked = torch.stack(global_expert_outputs, dim=1)  # (B, E, d_e)
    return _diversity_loss(stacked)
