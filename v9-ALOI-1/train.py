# train.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
import warnings
from sklearn.exceptions import ConvergenceWarning
import logging
from datetime import datetime
import csv
from torch.optim.lr_scheduler import ReduceLROnPlateau
import copy
import argparse

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")

from utils.config import load_config
from data.dataloader import get_dataloader
from models.model import FinalEnhancedModel, distillation_loss
from losses.reconstruction_loss import reconstruction_loss
from losses.contrastive_loss import infonce_loss, hsic_loss
from losses.expert_balance_loss import local_balance_loss, global_balance_loss
from losses.expert_diversity_loss import local_diversity_loss, global_diversity_loss
from losses.custom_losses import global_local_infonce_loss   # ← 新的 GL-InfoNCE
from utils.metrics import compute_metrics


class EarlyStopping:
    """Early stops the training if ACC doesn't improve after a given patience."""
    def __init__(self, patience=15, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_acc = 0.0
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, acc, model):
        score = acc
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(acc, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(acc, model)
            self.counter = 0

    def save_checkpoint(self, acc, model):
        if self.verbose:
            self.trace_func(f'ACC improved ({self.best_acc:.6f} --> {acc:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.best_acc = acc


def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"train_{timestamp}.log")
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    return os.path.join(log_dir, f"metrics_{timestamp}.csv")


def train(cfg):
    device = torch.device(cfg.train.device if torch.cuda.is_available() else 'cpu')
    metrics_file = setup_logging(cfg.train.log_dir)

    # —— 显式传入 split_ratio / seed，确保可复现 ——
    train_loader, test_loader, dataset, num_views, view_dims = get_dataloader(
        cfg.data.mat_file,
        cfg.train.batch_size,
        cfg.train.num_workers,
        shuffle=True,
        split_ratio=getattr(cfg, "split_ratio", 0.8),
        seed=getattr(cfg, "seed", 42)
    )

    # 自动根据数据集标签数设置聚类数量，兼容 Caltech101 等大规模数据集
    num_clusters = int(torch.unique(dataset.labels).numel())
    cfg.model.num_clusters = num_clusters

    model = FinalEnhancedModel(cfg, num_views, view_dims).to(device)
    teacher_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True)

    best_acc = 0.0
    early_stopping = EarlyStopping(patience=cfg.train.patience, verbose=True,
                                   path=os.path.join(cfg.train.checkpoint_dir, 'best_model.pth'))

    gl_temp = getattr(cfg.train, "gl_temp", getattr(cfg.model, "temp", 0.40))

    with open(metrics_file, 'w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            'epoch', 'total_loss', 'rec_loss', 'mv_infonce_loss', 'hsic_loss',
            'gl_infonce_loss', 'bal_loc_loss', 'div_loc_loss', 'bal_glo_loss', 'div_glo_loss',
            'acc', 'nmi', 'ari', 'lr'
        ])

        for epoch in range(1, cfg.train.epochs + 1):
            model.train()
            epoch_loss = 0.0

            for views, _ in train_loader:
                views = [v.to(device) for v in views]

                (recon_views, H_loc_list, H_glo, student_logits,
                 local_scores, local_expert_outs, global_scores, global_expert_outs) = model(views)

                # —— 局部多视图 InfoNCE ——
                H_loc_stacked = torch.stack(H_loc_list, dim=1)  # (B, V, d)
                loss_mv_infonce = infonce_loss(H_loc_stacked, temperature=cfg.model.temp)

                # —— 统一 HSIC：视图间两两配对取均值（在“局部专家拼接表示”上）——
                loss_hsic = 0.0
                agg_expert_outs = [torch.cat(view_experts, dim=1) for view_experts in local_expert_outs]  # 每视图 (B, E*d_e)
                V = len(agg_expert_outs)
                if V > 1:
                    num_pairs = 0
                    for i in range(V):
                        for j in range(i + 1, V):
                            loss_hsic += hsic_loss(agg_expert_outs[i], agg_expert_outs[j], kernel_type='linear')
                            num_pairs += 1
                    loss_hsic = loss_hsic / max(num_pairs, 1)

                # —— 全局–局部 InfoNCE（对称式，投影头）——
                H_loc_agg = model.aggregator(H_loc_list)
                z_g = model.proj_glo(H_glo)
                z_l = model.proj_loc(H_loc_agg)
                loss_gl_infonce = global_local_infonce_loss(z_g, z_l, temperature=gl_temp, symmetric=True, stop_grad="none")

                # —— 专家正则 ——
                loss_bal_loc = local_balance_loss(local_scores)
                loss_div_loc = local_diversity_loss(local_expert_outs)
                loss_bal_glo = global_balance_loss(global_scores)
                loss_div_glo = global_diversity_loss(global_expert_outs)

                # —— 重建 ——
                loss_rec = reconstruction_loss(views, recon_views)

                total_loss = (cfg.train.rec_weight * loss_rec +
                              cfg.train.ctr_weight * loss_mv_infonce +
                              cfg.train.hsic_weight * loss_hsic +
                              cfg.train.global_local_weight * loss_gl_infonce +
                              cfg.train.bal_loc_weight * loss_bal_loc +
                              cfg.train.div_loc_weight * loss_div_loc +
                              cfg.train.bal_glo_weight * loss_bal_glo +
                              cfg.train.div_glo_weight * loss_div_glo)

                # —— 知识蒸馏 ——
                if teacher_model is not None:
                    teacher_model.eval()
                    with torch.no_grad():
                        _, _, _, teacher_logits, _, _, _, _ = teacher_model(views)
                    loss_distill = distillation_loss(student_logits, teacher_logits, cfg.train.distill_temp)
                    total_loss += cfg.train.distill_weight * loss_distill

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                # —— EMA 更新教师 ——
                with torch.no_grad():
                    ema_decay = cfg.train.ema_decay
                    for tp, sp in zip(teacher_model.parameters(), model.parameters()):
                        tp.data.mul_(ema_decay).add_(sp.data, alpha=1 - ema_decay)

                epoch_loss += total_loss.item()

            # —— 评估 ——
            model.eval()
            all_H, all_labels = [], []
            with torch.no_grad():
                for views, labels in test_loader:
                    views = [v.to(device) for v in views]
                    _, H_loc_list, *_ = model(views)
                    agg_H = model.aggregator(H_loc_list)
                    all_H.append(agg_H.cpu())
                    all_labels.append(labels)
            all_H = torch.cat(all_H, dim=0).numpy()
            all_labels = torch.cat(all_labels, dim=0).numpy()

            kmeans = KMeans(n_clusters=cfg.model.num_clusters, n_init=cfg.train.kmeans_n_init, random_state=cfg.seed)
            y_pred = kmeans.fit_predict(all_H)
            metrics = compute_metrics(all_labels, y_pred)
            acc, nmi, ari = metrics['ACC'], metrics['NMI'], metrics['ARI']

            current_lr = optimizer.param_groups[0]['lr']
            logging.info(f"Epoch {epoch}/{cfg.train.epochs} - Loss: {epoch_loss/len(train_loader):.4f} "
                         f"| ACC: {acc:.4f}, NMI: {nmi:.4f}, ARI: {ari:.4f} | LR: {current_lr:.6f}")
            csv_writer.writerow([
                epoch, epoch_loss/len(train_loader), loss_rec.item(), loss_mv_infonce.item(),
                loss_hsic.item() if isinstance(loss_hsic, torch.Tensor) else loss_hsic,
                loss_gl_infonce.item(), loss_bal_loc.item(), loss_div_loc.item(),
                loss_bal_glo.item(), loss_div_glo.item(), acc, nmi, ari, current_lr
            ])

            if acc > best_acc:
                best_acc = acc

            scheduler.step(acc)
            early_stopping(acc, model)
            if early_stopping.early_stop:
                logging.info("Early stopping due to no improvement in ACC.")
                break

    logging.info(f"Training finished. Best ACC from EarlyStopping: {early_stopping.best_acc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to the config file.')
    parser.add_argument('--log_dir', type=str, help='Path to the log directory.')
    parser.add_argument('--checkpoint_dir', type=str, help='Path to the checkpoint directory.')
    parser.add_argument('--lr', type=float, help='Learning rate to override config file.')
    parser.add_argument('--weight_decay', type=float, help='Weight decay to override config file.')
    parser.add_argument('--global_local_weight', type=float, help='Weight for global-local loss to override config file.')
    parser.add_argument('--feature_dim', type=int, help='Feature dimension for encoders and MoEs to override config file.')
    parser.add_argument('--gl_temp', type=float, help='Temperature for GL-InfoNCE.')

    args = parser.parse_args()
    cfg = load_config(args.config)

    # 路径修复 & 覆盖
    config_dir = os.path.dirname(os.path.abspath(args.config))
    if not os.path.isabs(cfg.data.mat_file):
        cfg.data.mat_file = os.path.join(config_dir, cfg.data.mat_file)
    if args.log_dir:
        cfg.train.log_dir = args.log_dir
    if args.checkpoint_dir:
        cfg.train.checkpoint_dir = args.checkpoint_dir
    if args.lr:
        cfg.train.lr = args.lr
    if args.weight_decay:
        cfg.train.weight_decay = args.weight_decay
    if args.global_local_weight:
        cfg.train.global_local_weight = args.global_local_weight
    if args.feature_dim:
        cfg.model.feature_dim = args.feature_dim
        cfg.model.local_output_dim = args.feature_dim
        cfg.global_moe.expert_output_dim = args.feature_dim
    if args.gl_temp:
        cfg.train.gl_temp = args.gl_temp

    os.makedirs(cfg.train.log_dir, exist_ok=True)
    os.makedirs(cfg.train.checkpoint_dir, exist_ok=True)
    train(cfg)
