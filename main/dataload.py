from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import sparse
from scipy.io import loadmat
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset


ArrayList = List[np.ndarray]
DEFAULT_DATASET = "data/Wikipedia.mat"
SPARSE_REDUCTION_DIM = 512


class MultiViewDataset(Dataset):
    def __init__(self, views: Sequence[np.ndarray], labels: Optional[np.ndarray] = None) -> None:
        if not views:
            raise ValueError("views must not be empty")
        self.views = [torch.from_numpy(view.astype(np.float32, copy=False)) for view in views]
        self.labels = None if labels is None else torch.from_numpy(labels.astype(np.int64, copy=False))
        self.num_samples = self.views[0].shape[0]
        for view in self.views[1:]:
            if view.shape[0] != self.num_samples:
                raise ValueError("all views must have the same number of samples")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        sample_views = [view[index] for view in self.views]
        label = -1 if self.labels is None else int(self.labels[index].item())
        return sample_views, label, index


def _to_view_list(view_container: np.ndarray) -> ArrayList:
    if view_container.dtype == object:
        flat = view_container.reshape(-1)
        return [item for item in flat]
    if view_container.ndim == 3:
        return [np.asarray(view_container[i]) for i in range(view_container.shape[0])]
    raise ValueError("unsupported view container format")


def _find_first_key(mapping: dict, candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in mapping:
            return key
    return None


def _encode_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.dtype == object:
        flat = labels.reshape(-1)
        if flat.size == 0:
            raise ValueError("label container is empty")
        labels = np.asarray(flat[0])
    labels = labels.reshape(-1)
    unique_labels = np.unique(labels)
    remap = {label: idx for idx, label in enumerate(unique_labels)}
    return np.asarray([remap[label] for label in labels], dtype=np.int64)


def _standardize_single_view(view: np.ndarray, num_samples: Optional[int]) -> np.ndarray:
    if sparse.issparse(view):
        matrix = view
        if num_samples is not None and matrix.shape[0] != num_samples and matrix.shape[1] == num_samples:
            matrix = matrix.T
        if num_samples is not None and matrix.shape[0] != num_samples:
            raise ValueError("a sparse view does not match the expected number of samples")
        max_components = min(SPARSE_REDUCTION_DIM, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if max_components >= 2 and matrix.shape[1] > SPARSE_REDUCTION_DIM:
            return TruncatedSVD(n_components=max_components, random_state=0).fit_transform(matrix)
        return matrix.toarray()

    array = np.asarray(view)
    if array.ndim == 0:
        raise ValueError("a view tensor must have at least one dimension")

    if num_samples is not None:
        if array.ndim == 2:
            if array.shape[0] == num_samples:
                return array
            if array.shape[1] == num_samples:
                return array.T
        else:
            if array.shape[0] == num_samples:
                return array.reshape(num_samples, -1)
            if array.shape[-1] == num_samples:
                return np.moveaxis(array, -1, 0).reshape(num_samples, -1)

    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim > 2:
        return array.reshape(array.shape[0], -1)
    return array


def _standardize_views(views: ArrayList, labels: Optional[np.ndarray]) -> ArrayList:
    num_samples = None if labels is None else int(labels.reshape(-1).shape[0])
    standardized: ArrayList = []
    for view in views:
        standardized.append(_standardize_single_view(view, num_samples))
    return standardized


def _load_mat_dataset(path: Path) -> Tuple[ArrayList, Optional[np.ndarray]]:
    mat = loadmat(path)
    explicit_view_keys = sorted(key for key in mat.keys() if key.startswith("X") and key[1:].isdigit())
    if explicit_view_keys:
        views = [np.asarray(mat[key]) for key in explicit_view_keys]
    else:
        view_key = _find_first_key(mat, ("X", "views", "data"))
        if view_key is None:
            raise KeyError(f"could not find view data in {path}")
        views = _to_view_list(mat[view_key])

    label_key = _find_first_key(mat, ("y", "Y", "labels", "gt", "truelabel", "truth"))
    labels = None if label_key is None else _encode_labels(mat[label_key])
    if not explicit_view_keys and "data" in mat and isinstance(mat["data"], np.ndarray) and mat["data"].dtype == object:
        views = [np.asarray(item) for item in mat["data"].reshape(-1)]
    views = _standardize_views(views, labels)
    return views, labels


def _load_npz_dataset(path: Path) -> Tuple[ArrayList, Optional[np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())

    if "views" in data:
        raw_views = data["views"]
        if isinstance(raw_views, np.ndarray) and raw_views.dtype == object:
            views = [np.asarray(item) for item in raw_views.reshape(-1)]
        else:
            raise ValueError("npz key 'views' must contain an object array of per-view matrices")
    else:
        view_keys = sorted(key for key in keys if key.lower().startswith("view"))
        if not view_keys:
            raise KeyError(f"could not find any view arrays in {path}")
        views = [np.asarray(data[key]) for key in view_keys]

    label_key = next((key for key in ("labels", "y", "Y", "truelabel") if key in data), None)
    labels = None if label_key is None else _encode_labels(data[label_key])
    views = _standardize_views(views, labels)
    return views, labels


def _normalize_views(views: ArrayList, strategy: str) -> ArrayList:
    normalized_views: ArrayList = []
    for view in views:
        if strategy == "standard":
            scaler = StandardScaler()
        elif strategy == "minmax":
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"unsupported normalization strategy: {strategy}")
        normalized_view = scaler.fit_transform(view.astype(np.float32))
        normalized_views.append(normalized_view.astype(np.float32))
    return normalized_views


def load_multiview_dataset(
    path: str | Path,
    normalize: bool = True,
    normalization: str = "minmax",
) -> Tuple[ArrayList, Optional[np.ndarray]]:
    dataset_path = resolve_dataset_path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    suffix = dataset_path.suffix.lower()
    if suffix == ".mat":
        views, labels = _load_mat_dataset(dataset_path)
    elif suffix == ".npz":
        views, labels = _load_npz_dataset(dataset_path)
    else:
        raise ValueError(f"unsupported dataset format: {suffix}")

    processed_views = [np.asarray(view, dtype=np.float32) for view in _standardize_views(views, labels)]
    if normalize:
        processed_views = _normalize_views(processed_views, strategy=normalization)

    return processed_views, labels


def resolve_dataset_path(path: str | Path) -> Path:
    dataset_path = Path(path)
    if dataset_path.exists():
        return dataset_path
    if dataset_path == Path(DEFAULT_DATASET):
        return Path(__file__).resolve().parent / dataset_path

    raw_name = dataset_path.name
    normalized_name = raw_name.lower()
    if dataset_path.suffix == "":
        candidate = Path("data") / f"{raw_name}.mat"
        if candidate.exists():
            return candidate
        for file_path in Path("data").glob("*.mat"):
            if file_path.stem.lower() == normalized_name:
                return file_path

    return dataset_path


def build_dataloader(
    views: Sequence[np.ndarray],
    labels: Optional[np.ndarray],
    batch_size: int,
    shuffle: bool,
    drop_last: bool = False,
) -> DataLoader:
    dataset = MultiViewDataset(views=views, labels=labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def get_input_dims(views: Sequence[np.ndarray]) -> List[int]:
    return [int(view.shape[1]) for view in views]


def infer_num_clusters(labels: Optional[np.ndarray], fallback: Optional[int] = None) -> int:
    if labels is not None:
        return int(np.unique(labels).size)
    if fallback is not None:
        return int(fallback)
    raise ValueError("num_clusters must be provided when labels are unavailable")
