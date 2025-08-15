import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


class MultiViewDataset(Dataset):

    def __init__(self, mat_file, transform=None):
        if not os.path.exists(mat_file):
            raise FileNotFoundError(f"Mat file not found: {mat_file}")

        mat = sio.loadmat(mat_file)
        if 'X' not in mat or 'Y' not in mat:
            raise KeyError(f"{mat_file} must contain variables 'X' and 'Y'.")

        X_cell = mat['X']
        if not isinstance(X_cell, np.ndarray) or X_cell.dtype != 'object':
            raise ValueError("X must be an object array of views")

        # 提取并标准化每个视图的数据
        self.X_list = []
        num_views = X_cell.shape[1]
        for v in range(num_views):
            Xv = X_cell[0, v]  # shape: (n_samples, n_features_v)
            # 零均值 + 单位方差标准化
            mean = Xv.mean(axis=0, keepdims=True)
            std = Xv.std(axis=0, keepdims=True)
            std[std == 0] = 1.0
            Xv_norm = (Xv - mean) / std
            self.X_list.append(torch.from_numpy(Xv_norm).float())

        # 读取标签并转换为一维 long Tensor
        Y = mat['Y']
        self.labels = torch.from_numpy(Y.squeeze().astype(np.int64))

        # 数据集参数
        self.num_views = num_views
        self.num_samples = self.labels.shape[0]
        self.transform = transform

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        try:
            # 返回视图特征列表和标签
            views = []
            for Xv in self.X_list:
                xv = Xv[idx]  # Tensor (n_features_v,)
                if self.transform:
                    xv = self.transform(xv)
                views.append(xv)
            label = self.labels[idx]
            return views, label
        except Exception as e:
            print(f"__getitem__ error at idx={idx}: {e}")
            raise
