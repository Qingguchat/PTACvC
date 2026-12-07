from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from dataload import DEFAULT_DATASET, build_dataloader, get_input_dims, infer_num_clusters, load_multiview_dataset
from loss import cluster_loss, guidance_loss, reconstruction_loss
from network import PromptGuidedMVC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a strict-unsupervised prompt-guided multi-view clustering model.")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--train-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--encoder-hidden", nargs="+", type=int, default=[500, 500, 2000])
    parser.add_argument("--gate-hidden-dim", type=int, default=256)
    parser.add_argument("--cluster-hidden-dim", type=int, default=100)
    parser.add_argument("--lambda-guide", type=float, default=1.0)
    parser.add_argument("--lambda-cluster", type=float, default=1.0)
    parser.add_argument("--guide-local-weight", type=float, default=0.4)
    parser.add_argument("--cluster-sigma", type=float, default=0.35)
    parser.add_argument(
        "--anchor-selection",
        choices=["silhouette", "max_dim"],
        default="silhouette",
    )
    parser.add_argument("--anchor-silhouette-sample-size", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--num-clusters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--normalization", choices=["minmax", "standard", "none"], default="none")
    parser.add_argument("--disable-vector-prompt", action="store_true")
    parser.add_argument("--disable-cluster-head", action="store_true")
    parser.add_argument("--output", type=str, default="runs/wikipedia.pth")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    if not metrics:
        return "metrics unavailable"
    return " ".join(f"{key}={value:.4f}" for key, value in metrics.items())


def select_anchor_view_by_max_dim(views: Sequence[np.ndarray]) -> int:
    return int(max(range(len(views)), key=lambda index: views[index].shape[1]))


def _single_view_silhouette_score(
    view: np.ndarray,
    num_clusters: int,
    seed: int,
    sample_size: Optional[int],
) -> float:
    num_samples = int(view.shape[0])
    if num_samples <= num_clusters or num_clusters < 2:
        return float("nan")

    if sample_size is not None and sample_size > 0 and sample_size < num_samples:
        rng = np.random.default_rng(seed)
        sample_indices = rng.choice(num_samples, size=int(sample_size), replace=False)
        score_view = view[sample_indices]
    else:
        score_view = view

    if int(score_view.shape[0]) <= num_clusters:
        return float("nan")

    n_init = 5 if num_clusters >= 100 or score_view.shape[0] >= 10000 else 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        prediction = KMeans(n_clusters=num_clusters, n_init=n_init, random_state=seed, max_iter=100).fit_predict(score_view)

    if np.unique(prediction).size < 2:
        return float("nan")

    return float(silhouette_score(score_view, prediction, metric="euclidean"))


def select_anchor_view_by_silhouette(
    views: Sequence[np.ndarray],
    num_clusters: int,
    seed: int = 0,
    sample_size: Optional[int] = 10000,
) -> Tuple[int, List[float]]:
    scores = [
        _single_view_silhouette_score(view=view, num_clusters=num_clusters, seed=seed, sample_size=sample_size)
        for view in views
    ]
    finite_scores = [(index, score) for index, score in enumerate(scores) if np.isfinite(score)]
    if not finite_scores:
        return select_anchor_view_by_max_dim(views), scores
    anchor_index = max(finite_scores, key=lambda item: (item[1], -item[0]))[0]
    return int(anchor_index), scores


def predict_with_kmeans(features: np.ndarray, num_clusters: int, seed: int) -> np.ndarray:
    n_init = 5 if num_clusters >= 100 or features.shape[0] >= 10000 else 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        return KMeans(n_clusters=num_clusters, n_init=n_init, random_state=seed, max_iter=300).fit_predict(features)


@torch.no_grad()
def evaluate(
    model: PromptGuidedMVC,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    labels: Optional[np.ndarray],
    num_clusters: Optional[int] = None,
    seed: int = 0,
    clustering: str = "auto",
) -> Dict[str, float]:
    model.eval()
    assignments: List[np.ndarray] = []
    fused_features: List[np.ndarray] = []
    use_cluster_head = bool(getattr(model, "use_cluster_head", True))
    use_kmeans = clustering == "kmeans_fused" or (clustering == "auto" and not use_cluster_head)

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
        if num_clusters is None:
            num_clusters = int(getattr(model, "num_clusters"))
        feature_array = np.concatenate(fused_features, axis=0)
        prediction = predict_with_kmeans(feature_array, int(num_clusters), seed)
    else:
        assignment_array = np.concatenate(assignments, axis=0)
        prediction = assignment_array.argmax(axis=1)
    return clustering_metrics(labels, prediction)


def pretrain_one_epoch(
    model: PromptGuidedMVC,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_rec = 0.0
    num_batches = 0

    for batch_views, _, _ in loader:
        batch_views = move_views_to_device(batch_views, device)
        outputs = model(batch_views)
        rec = reconstruction_loss(batch_views, outputs["reconstructions"])
        optimizer.zero_grad()
        rec.backward()
        optimizer.step()
        total_rec += float(rec.item())
        num_batches += 1

    divisor = max(num_batches, 1)
    return {"loss": total_rec / divisor, "rec": total_rec / divisor}


def train_one_epoch(
    model: PromptGuidedMVC,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_guide: float,
    lambda_cluster: float,
    guide_local_weight: float,
    cluster_sigma: float,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_rec = 0.0
    total_guide = 0.0
    total_cluster = 0.0
    num_batches = 0

    for batch_views, _, _ in loader:
        batch_views = move_views_to_device(batch_views, device)
        outputs = model(batch_views)
        rec = reconstruction_loss(batch_views, outputs["reconstructions"])
        if bool(getattr(model, "use_vector_prompt", True)):
            guide = guidance_loss(
                refined_latents=outputs["refined_latents"],
                quality_prompt=outputs["quality_prompt"],
                local_prompts=outputs["local_prompts"],
                local_weight=guide_local_weight,
                anchor_index=model.anchor_view,
            )
        else:
            guide = rec.new_tensor(0.0)
        if bool(getattr(model, "use_cluster_head", True)):
            cluster = cluster_loss(
                fused_assignment=outputs["fused_assignment"],
                hidden_feature=outputs["hidden_feature"],
                rel_sigma=cluster_sigma,
            )
        else:
            cluster = rec.new_tensor(0.0)
        loss = rec + lambda_guide * guide + lambda_cluster * cluster

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_rec += float(rec.item())
        total_guide += float(guide.item())
        total_cluster += float(cluster.item())
        num_batches += 1

    divisor = max(num_batches, 1)
    return {
        "loss": total_loss / divisor,
        "rec": total_rec / divisor,
        "guide": total_guide / divisor,
        "cluster": total_cluster / divisor,
    }


def save_checkpoint(
    model: PromptGuidedMVC,
    output_path: Path,
    args: argparse.Namespace,
    input_dims: Sequence[int],
    num_clusters: int,
    anchor_scores: Sequence[float],
) -> None:
    checkpoint = {
        "model_state": model.state_dict(),
        "config": {
            "input_dims": list(input_dims),
            "num_clusters": int(num_clusters),
            "latent_dim": int(args.latent_dim),
            "encoder_hidden": list(args.encoder_hidden),
            "gate_hidden_dim": int(args.gate_hidden_dim),
            "cluster_hidden_dim": int(args.cluster_hidden_dim),
            "anchor_view": int(model.anchor_view),
            "anchor_selection": str(args.anchor_selection),
            "anchor_scores": [None if not np.isfinite(score) else float(score) for score in anchor_scores],
            "dataset": str(args.dataset),
            "normalization": str(args.normalization),
            "use_vector_prompt": not bool(getattr(args, "disable_vector_prompt", False)),
            "use_cluster_head": not bool(getattr(args, "disable_cluster_head", False)),
        },
        "train_args": vars(args),
    }
    torch.save(checkpoint, output_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in the current Python environment")
    device = requested_device

    normalize = args.normalization != "none"
    normalization = "minmax" if args.normalization == "none" else args.normalization
    views, labels = load_multiview_dataset(args.dataset, normalize=normalize, normalization=normalization)
    input_dims = get_input_dims(views)
    num_clusters = infer_num_clusters(labels, args.num_clusters)
    if args.anchor_selection == "silhouette":
        anchor_view, anchor_scores = select_anchor_view_by_silhouette(
            views=views,
            num_clusters=num_clusters,
            seed=args.seed,
            sample_size=args.anchor_silhouette_sample_size,
        )
    else:
        anchor_view = select_anchor_view_by_max_dim(views)
        anchor_scores = [float("nan") for _ in views]

    train_batch_size = min(args.batch_size, len(views[0]))
    train_loader = build_dataloader(views, labels, batch_size=train_batch_size, shuffle=True, drop_last=True)
    eval_loader = build_dataloader(views, labels, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = PromptGuidedMVC(
        input_dims=input_dims,
        num_clusters=num_clusters,
        latent_dim=args.latent_dim,
        encoder_hidden_dims=args.encoder_hidden,
        gate_hidden_dim=args.gate_hidden_dim,
        cluster_hidden_dim=args.cluster_hidden_dim,
        anchor_view=anchor_view,
        use_vector_prompt=not args.disable_vector_prompt,
        use_cluster_head=not args.disable_cluster_head,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"dataset={args.dataset} samples={views[0].shape[0]} views={len(views)} "
        f"clusters={num_clusters} device={device} normalization={args.normalization} train_batch_size={train_batch_size} "
        f"anchor_view={anchor_view} anchor_selection={args.anchor_selection} "
        f"use_vector_prompt={not args.disable_vector_prompt} use_cluster_head={not args.disable_cluster_head} "
        f"anchor_scores={[None if not np.isfinite(score) else round(float(score), 6) for score in anchor_scores]}"
    )

    final_metrics: Dict[str, float] = {}

    for epoch in range(1, args.pretrain_epochs + 1):
        stats = pretrain_one_epoch(model, train_loader, optimizer, device)
        if epoch % args.eval_interval == 0 or epoch == args.pretrain_epochs:
            metrics = evaluate(model, eval_loader, device, labels, num_clusters=num_clusters, seed=args.seed)
            print(f"pretrain epoch={epoch:03d} loss={stats['loss']:.4f} rec={stats['rec']:.4f} {format_metrics(metrics)}")
            final_metrics = metrics

    for epoch in range(1, args.train_epochs + 1):
        stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            lambda_guide=args.lambda_guide,
            lambda_cluster=args.lambda_cluster,
            guide_local_weight=args.guide_local_weight,
            cluster_sigma=args.cluster_sigma,
        )
        if epoch % args.eval_interval == 0 or epoch == args.train_epochs:
            metrics = evaluate(model, eval_loader, device, labels, num_clusters=num_clusters, seed=args.seed)
            print(
                f"train epoch={epoch:03d} loss={stats['loss']:.4f} rec={stats['rec']:.4f} "
                f"guide={stats['guide']:.4f} cluster={stats['cluster']:.4f} {format_metrics(metrics)}"
            )
            final_metrics = metrics

    if not final_metrics:
        final_metrics = evaluate(model, eval_loader, device, labels, num_clusters=num_clusters, seed=args.seed)
        print(f"final evaluation {format_metrics(final_metrics)}")

    save_checkpoint(model, output_path, args, input_dims, num_clusters, anchor_scores)
    print(f"saved checkpoint to {output_path}")
    print(f"final {format_metrics(final_metrics)}")
    print(json.dumps({"checkpoint": str(output_path), "final_metrics": final_metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
