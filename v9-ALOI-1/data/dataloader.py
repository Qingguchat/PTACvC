# data/dataloader.py
import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, Subset
from .dataset import MultiViewDataset
from sklearn.model_selection import train_test_split


def get_dataloader(
    mat_file: str,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    split_ratio: float = 0.8,
    seed: int = 42
):
    dataset = MultiViewDataset(mat_file)
    if len(dataset) == 0:
        raise ValueError(f"数据集为空，请检查 {mat_file} 的内容！")

    indices = np.arange(len(dataset))
    train_idx, test_idx = train_test_split(indices, test_size=1 - split_ratio, random_state=seed, shuffle=True)

    train_subset = Subset(dataset, train_idx)
    test_subset = Subset(dataset, test_idx)

    # 生成器与 DataLoader 优化
    generator = torch.Generator()
    generator.manual_seed(seed)
    pin = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
        generator=generator,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
        generator=generator,
        drop_last=False,
    )

    num_views = dataset.num_views
    view_dims = [Xv.shape[1] for Xv in dataset.X_list]
    print(f"[get_dataloader] train_loader 构建成功，batch_size={batch_size}，num_workers={num_workers}")
    print(f"  训练集样本数: {len(train_subset)}，测试集样本数: {len(test_subset)}")
    print(f"  视图数: {num_views}")
    print(f"  每个视图特征维度: {view_dims}")
    return train_loader, test_loader, dataset, num_views, view_dims
