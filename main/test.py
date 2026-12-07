from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
import warnings

from dataload import build_dataloader, load_multiview_dataset
from network import PromptGuidedMVC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a prompt-guided unsupervised multi-view clustering model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--clustering", choices=["auto", "assign", "kmeans_fused"], default="auto")
    return parser.parse_args()


def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    dim = max(y_pred.max(), y_true.max()) + 1
    weight = np.zeros((dim, dim), dtype=np.int64)
    for idx in range(y_pred.size):
        weight[y_pred[idx], y_true[idx]] += 1
    row_index, col_index = linear_sum_assignment(weight.max() - weight)
    matched = sum(weight[row, col] for row, col in zip(row_index, col_index))
    return float(matched) / float(y_pred.size)


def aligned_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    dim = max(y_pred.max(), y_true.max()) + 1
    weight = np.zeros((dim, dim), dtype=np.int64)
    for idx in range(y_pred.size):
        weight[y_pred[idx], y_true[idx]] += 1
    row_index, col_index = linear_sum_assignment(weight.max() - weight)
    remap = {row: col for row, col in zip(row_index, col_index)}
    aligned_pred = np.asarray([remap.get(label, label) for label in y_pred], dtype=np.int64)
    return float(f1_score(y_true, aligned_pred, average="macro"))


def clustering_metrics(y_true: Optional[np.ndarray], y_pred: np.ndarray) -> Dict[str, float]:
    if y_true is None:
        return {}
    return {
        "ACC": cluster_acc(y_true, y_pred),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "F1": aligned_macro_f1(y_true, y_pred),
    }


def move_views_to_device(batch_views: Sequence[torch.Tensor], device: torch.device) -> List[torch.Tensor]:
    return [view.float().to(device) for view in batch_views]


def format_metrics(metrics: Dict[str, float]) -> str:
    return " ".join(f"{key}={value:.4f}" for key, value in metrics.items())


def predict_with_kmeans(features: np.ndarray, num_clusters: int, seed: int) -> np.ndarray:
    n_init = 5 if num_clusters >= 100 or features.shape[0] >= 10000 else 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        return KMeans(n_clusters=num_clusters, n_init=n_init, random_state=seed, max_iter=300).fit_predict(features)


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in the current Python environment")
    device = requested_device

    dataset_path = args.dataset or config["dataset"]
    normalization = config.get("normalization", "minmax")
    normalize = normalization != "none"
    dataset_normalization = "minmax" if normalization == "none" else normalization

    views, labels = load_multiview_dataset(dataset_path, normalize=normalize, normalization=dataset_normalization)
    loader = build_dataloader(views, labels, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = PromptGuidedMVC(
        input_dims=config["input_dims"],
        num_clusters=config["num_clusters"],
        latent_dim=config["latent_dim"],
        encoder_hidden_dims=config["encoder_hidden"],
        gate_hidden_dim=config["gate_hidden_dim"],
        cluster_hidden_dim=config["cluster_hidden_dim"],
        anchor_view=config.get("anchor_view"),
        use_vector_prompt=config.get("use_vector_prompt", True),
        use_cluster_head=config.get("use_cluster_head", True),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    assignments: List[np.ndarray] = []
    fused_features: List[np.ndarray] = []
    use_cluster_head = bool(config.get("use_cluster_head", True))
    use_kmeans = args.clustering == "kmeans_fused" or (args.clustering == "auto" and not use_cluster_head)
    with torch.no_grad():
        for batch_views, _, _ in loader:
            batch_views = move_views_to_device(batch_views, device)
            outputs = model(batch_views)
            if use_kmeans:
                fused_features.append(outputs["fused_feature"].cpu().numpy())
            else:
                fused_assignment = outputs["fused_assignment"]
                if fused_assignment is None:
                    raise ValueError("assignment evaluation requires a cluster head")
                assignments.append(fused_assignment.cpu().numpy())

    if use_kmeans:
        feature_array = np.concatenate(fused_features, axis=0)
        seed = int(checkpoint.get("train_args", {}).get("seed", 0))
        prediction = predict_with_kmeans(feature_array, int(config["num_clusters"]), seed)
        clustering_name = "kmeans_fused"
    else:
        assignment_array = np.concatenate(assignments, axis=0)
        prediction = assignment_array.argmax(axis=1)
        clustering_name = "assign"

    metrics = clustering_metrics(labels, prediction)
    print(f"checkpoint={args.checkpoint}")
    print(f"dataset={dataset_path}")
    print(f"clustering={clustering_name}")
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()
