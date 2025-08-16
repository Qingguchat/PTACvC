# hyperparameter_search.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from sklearn.cluster import KMeans
import warnings
from sklearn.exceptions import ConvergenceWarning
import logging
from datetime import datetime
import csv
from torch.optim.lr_scheduler import ReduceLROnPlateau
import copy
import random
import numpy as np
import itertools
from typing import Dict, Any, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")

from utils.config import load_config
from data.dataloader import get_dataloader
from models.model import FinalEnhancedModel, distillation_loss
from losses.reconstruction_loss import reconstruction_loss
from losses.contrastive_loss import infonce_loss, hsic_loss
from losses.expert_balance_loss import local_balance_loss, global_balance_loss
from losses.expert_diversity_loss import local_diversity_loss, global_diversity_loss
from losses.custom_losses import global_local_infonce_loss
from utils.metrics import compute_metrics


def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience=15, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience; self.verbose = verbose
        self.counter = 0; self.best_score = None; self.early_stop = False
        self.best_acc = 0.0; self.delta = delta; self.path = path; self.trace_func = trace_func

    def __call__(self, acc, model):
        score = acc
        if self.best_score is None:
            self.best_score = score; self.save_checkpoint(acc, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience: self.early_stop = True
        else:
            self.best_score = score; self.save_checkpoint(acc, model); self.counter = 0

    def save_checkpoint(self, acc, model):
        if self.verbose: self.trace_func(f'ACC improved ({self.best_acc:.6f} --> {acc:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path); self.best_acc = acc


def setup_logging_for_search(base_log_dir: str, param_combo: Dict[str, Any]) -> Tuple[str, str]:
    param_str = "_".join([f"{k}{v}" for k, v in param_combo.items()])
    log_dir = os.path.join(base_log_dir, param_str); os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"train_{timestamp}.log")
    logger_name = f"logger_{param_str}"
    logger = logging.getLogger(logger_name); logger.handlers = []; logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(log_file); file_handler.setFormatter(formatter); logger.addHandler(file_handler)
    metrics_file = os.path.join(log_dir, f"metrics_{timestamp}.csv")
    return metrics_file, logger_name


def update_config_with_params(cfg: Any, params: Dict[str, Any]) -> Any:
    cfg_copy = copy.deepcopy(cfg)
    if 'lr' in params: cfg_copy.train.lr = params['lr']
    if 'weight_decay' in params: cfg_copy.train.weight_decay = params['weight_decay']
    if 'global_local_weight' in params: cfg_copy.train.global_local_weight = params['global_local_weight']
    if 'feature_dim' in params:
        cfg_copy.model.feature_dim = params['feature_dim']
        cfg_copy.model.local_output_dim = params['feature_dim']
        cfg_copy.local_moe.expert_output_dim = params['feature_dim']
        cfg_copy.global_moe.expert_output_dim = params['feature_dim']
    if 'gl_temp' in params: cfg_copy.train.gl_temp = params['gl_temp']
    return cfg_copy


def train_single_experiment(cfg: Any, param_combo: Dict[str, Any], base_log_dir: str, base_checkpoint_dir: str) -> float:
    updated_cfg = update_config_with_params(cfg, param_combo)
    metrics_file, logger_name = setup_logging_for_search(base_log_dir, param_combo)
    logger = logging.getLogger(logger_name)
    param_str = "_".join([f"{k}{v}" for k, v in param_combo.items()])
    checkpoint_dir = os.path.join(base_checkpoint_dir, param_str); os.makedirs(checkpoint_dir, exist_ok=True)
    logger.info(f"开始训练参数组合: {param_combo}")

    device = torch.device(updated_cfg.train.device if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader, dataset, num_views, view_dims = get_dataloader(
        updated_cfg.data.mat_file,
        updated_cfg.train.batch_size,
        updated_cfg.train.num_workers,
        shuffle=True,
        split_ratio=getattr(updated_cfg, "split_ratio", 0.8),
        seed=getattr(updated_cfg, "seed", 42)
    )

    # 根据数据集动态设置聚类数量
    num_clusters = int(torch.unique(dataset.labels).numel())
    updated_cfg.model.num_clusters = num_clusters

    model = FinalEnhancedModel(updated_cfg, num_views, view_dims).to(device)
    teacher_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(updated_cfg.train.lr),
                                  weight_decay=float(updated_cfg.train.weight_decay))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=False)

    best_acc = 0.0
    early_stopping = EarlyStopping(patience=updated_cfg.train.patience, verbose=False,
                                   path=os.path.join(checkpoint_dir, 'best_model.pth'))

    gl_temp = getattr(updated_cfg.train, "gl_temp", getattr(updated_cfg.model, "temp", 0.40))

    with open(metrics_file, 'w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['epoch', 'total_loss', 'rec_loss', 'mv_infonce_loss', 'hsic_loss',
                             'gl_infonce_loss', 'bal_loc_loss', 'div_loc_loss', 'bal_glo_loss',
                             'div_glo_loss', 'acc', 'nmi', 'ari', 'lr'])

        for epoch in range(1, updated_cfg.train.epochs + 1):
            model.train(); epoch_loss = 0.0

            for views, _ in train_loader:
                views = [v.to(device) for v in views]
                (recon_views, H_loc_list, H_glo, student_logits,
                 local_scores, local_expert_outs, global_scores, global_expert_outs) = model(views)

                H_loc_stacked = torch.stack(H_loc_list, dim=1)
                loss_mv_infonce = infonce_loss(H_loc_stacked, temperature=updated_cfg.model.temp)

                loss_hsic = 0.0
                agg_expert_outs = [torch.cat(view_experts, dim=1) for view_experts in local_expert_outs]
                V = len(agg_expert_outs)
                if V > 1:
                    num_pairs = 0
                    for i in range(V):
                        for j in range(i + 1, V):
                            loss_hsic += hsic_loss(agg_expert_outs[i], agg_expert_outs[j], kernel_type='linear')
                            num_pairs += 1
                    loss_hsic = loss_hsic / max(num_pairs, 1)

                H_loc_agg = model.aggregator(H_loc_list)
                z_g = model.proj_glo(H_glo)
                z_l = model.proj_loc(H_loc_agg)
                loss_gl_infonce = global_local_infonce_loss(z_g, z_l, temperature=gl_temp, symmetric=True)

                loss_bal_loc = local_balance_loss(local_scores)
                loss_div_loc = local_diversity_loss(local_expert_outs)
                loss_bal_glo = global_balance_loss(global_scores)
                loss_div_glo = global_diversity_loss(global_expert_outs)
                loss_rec = reconstruction_loss(views, recon_views)

                total_loss = (updated_cfg.train.rec_weight * loss_rec +
                              updated_cfg.train.ctr_weight * loss_mv_infonce +
                              updated_cfg.train.hsic_weight * loss_hsic +
                              updated_cfg.train.global_local_weight * loss_gl_infonce +
                              updated_cfg.train.bal_loc_weight * loss_bal_loc +
                              updated_cfg.train.div_loc_weight * loss_div_loc +
                              updated_cfg.train.bal_glo_weight * loss_bal_glo +
                              updated_cfg.train.div_glo_weight * loss_div_glo)

                if teacher_model is not None:
                    teacher_model.eval()
                    with torch.no_grad():
                        _, _, _, teacher_logits, _, _, _, _ = teacher_model(views)
                    loss_distill = distillation_loss(student_logits, teacher_logits, updated_cfg.train.distill_temp)
                    total_loss += updated_cfg.train.distill_weight * loss_distill

                optimizer.zero_grad(); total_loss.backward(); optimizer.step()

                with torch.no_grad():
                    ema_decay = updated_cfg.train.ema_decay
                    for tp, sp in zip(teacher_model.parameters(), model.parameters()):
                        tp.data.mul_(ema_decay).add_(sp.data, alpha=1 - ema_decay)

                epoch_loss += total_loss.item()

            model.eval(); all_H, all_labels = [], []
            with torch.no_grad():
                for views, labels in test_loader:
                    views = [v.to(device) for v in views]
                    _, H_loc_list, *_ = model(views)
                    agg_H = model.aggregator(H_loc_list)
                    all_H.append(agg_H.cpu()); all_labels.append(labels)
            all_H = torch.cat(all_H, dim=0).numpy()
            all_labels = torch.cat(all_labels, dim=0).numpy()

            kmeans = KMeans(n_clusters=updated_cfg.model.num_clusters, n_init=updated_cfg.train.kmeans_n_init,
                            random_state=updated_cfg.seed)
            y_pred = kmeans.fit_predict(all_H)
            metrics = compute_metrics(all_labels, y_pred)
            acc, nmi, ari = metrics['ACC'], metrics['NMI'], metrics['ARI']

            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"Epoch {epoch}/{updated_cfg.train.epochs} - Loss: {epoch_loss / len(train_loader):.4f} "
                        f"| ACC: {acc:.4f}, NMI: {nmi:.4f}, ARI: {ari:.4f}")
            csv_writer.writerow([epoch, epoch_loss / len(train_loader), loss_rec.item(), loss_mv_infonce.item(),
                                 loss_hsic.item() if isinstance(loss_hsic, torch.Tensor) else loss_hsic,
                                 loss_gl_infonce.item(), loss_bal_loc.item(), loss_div_loc.item(),
                                 loss_bal_glo.item(), loss_div_glo.item(), acc, nmi, ari, current_lr])

            if acc > best_acc: best_acc = acc
            scheduler.step(acc); early_stopping(acc, model)
            if early_stopping.early_stop:
                logger.info("Early stopping due to no improvement in ACC."); break

    logger.info(f"参数组合 {param_combo} 训练完成. 最佳ACC: {early_stopping.best_acc:.4f}")
    return early_stopping.best_acc


def hyperparameter_search(cfg: Any):
    search_space = {
        'lr': [0.0001, 0.0005],
        'weight_decay': [0.0005, 0.001],
        'global_local_weight': [0.6, 0.8, 1.0],
        'feature_dim': [256, 512],
        'gl_temp': [0.35, 0.40, 0.45],
    }

    param_names = list(search_space.keys())
    param_values = list(search_space.values())
    all_combinations = list(itertools.product(*param_values))

    print(f"总共需要搜索 {len(all_combinations)} 个参数组合")
    base_log_dir = os.path.join(os.path.dirname(__file__), '..', 'v6_logs')
    base_checkpoint_dir = os.path.join(os.path.dirname(__file__), '..', 'v6_checkpoints')
    os.makedirs(base_log_dir, exist_ok=True); os.makedirs(base_checkpoint_dir, exist_ok=True)

    results = []; best_acc = 0.0; best_params = None
    set_seed(cfg.seed)

    for i, combination in enumerate(all_combinations, 1):
        param_combo = dict(zip(param_names, combination))
        print(f"\n{'=' * 50}\n进度: {i}/{len(all_combinations)}\n当前参数组合: {param_combo}\n{'=' * 50}")
        try:
            final_acc = train_single_experiment(cfg, param_combo, base_log_dir, base_checkpoint_dir)
            results.append({'params': param_combo, 'acc': final_acc})
            if final_acc > best_acc:
                best_acc = final_acc; best_params = param_combo
                print(f"🎉 发现新的最佳结果! ACC: {final_acc:.4f}")
            print(f"当前组合完成，ACC: {final_acc:.4f}")
        except Exception as e:
            print(f"❌ 参数组合 {param_combo} 训练失败: {str(e)}"); continue

    results_file = os.path.join(base_log_dir, 'search_results.csv')
    with open(results_file, 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['lr', 'weight_decay', 'global_local_weight', 'feature_dim', 'gl_temp', 'acc'])
        for r in results:
            row = [r['params']['lr'], r['params']['weight_decay'], r['params']['global_local_weight'],
                   r['params']['feature_dim'], r['params']['gl_temp'], r['acc']]
            writer.writerow(row)

    print(f"\n{'=' * 60}\n🏆 超参数搜索完成！\n🏆 最佳参数组合: {best_params}\n🏆 最佳ACC: {best_acc:.4f}\n📊 搜索结果已保存到: {results_file}\n{'=' * 60}")
    return best_params, best_acc, results


if __name__ == '__main__':
    config_path = 'config.yaml'
    cfg = load_config(config_path)
    config_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(cfg.data.mat_file):
        cfg.data.mat_file = os.path.join(config_dir, cfg.data.mat_file)
    best_params, best_acc, all_results = hyperparameter_search(cfg)
