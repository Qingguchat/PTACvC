
import torch
from typing import List

def balance_loss(scores: torch.Tensor) -> torch.Tensor:

    # 批次内对每个专家的平均激活概率
    mean_scores = torch.mean(scores, dim=0)  # (E,)
    # 理想均匀概率
    E = scores.size(1)
    uniform = torch.full_like(mean_scores, 1.0 / E)
    # 平方差和
    loss = torch.sum((mean_scores - uniform) ** 2)
    return loss


def local_balance_loss(local_scores: List[torch.Tensor]) -> torch.Tensor:

    losses = [balance_loss(scores) for scores in local_scores]
    # 各视图损失均值
    return torch.stack(losses).mean()


def global_balance_loss(global_scores: torch.Tensor) -> torch.Tensor:

    return balance_loss(global_scores)
