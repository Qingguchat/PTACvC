
import torch

def hsic_loss(X, Y, kernel_type='linear'):
    """
    Optimized HSIC loss using linear kernel for efficiency.
    Args:
        X, Y: Input tensors of shape (batch_size, feature_dim)
        kernel_type: 'linear' for efficiency, 'gaussian' for higher quality (slower)
    Returns:
        HSIC loss value
    """
    m = X.size(0)
    
    X_centered = X - X.mean(dim=0, keepdim=True)
    Y_centered = Y - Y.mean(dim=0, keepdim=True)
    
    if kernel_type == 'linear':
        K = torch.matmul(X_centered, X_centered.t())
        L = torch.matmul(Y_centered, Y_centered.t())
    elif kernel_type == 'gaussian':
        sigma_x = X.std() + 1e-8
        sigma_y = Y.std() + 1e-8
        K = torch.exp(-torch.cdist(X, X, p=2).pow(2) / (2 * sigma_x**2))
        L = torch.exp(-torch.cdist(Y, Y, p=2).pow(2) / (2 * sigma_y**2))
        
        K = K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()
        L = L - L.mean(dim=0, keepdim=True) - L.mean(dim=1, keepdim=True) + L.mean()
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")
    
    hsic = torch.trace(torch.matmul(K, L)) / (m * m)
    
    return hsic

import torch.nn.functional as F

def infonce_loss(features, temperature=0.5):
    """
    Simplified and efficient InfoNCE loss for multi-view contrastive learning.
    """
    batch_size, num_views, feature_dim = features.shape
    
    features_flat = features.view(-1, feature_dim)
    features_flat = F.normalize(features_flat, p=2, dim=1)
    
    sim_matrix = torch.matmul(features_flat, features_flat.T) / temperature
    
    positive_mask = torch.zeros_like(sim_matrix)
    for i in range(batch_size):
        start_idx = i * num_views
        end_idx = (i + 1) * num_views
        positive_mask[start_idx:end_idx, start_idx:end_idx] = 1.0
    
    eye_mask = torch.eye(sim_matrix.size(0), device=sim_matrix.device)
    positive_mask = positive_mask - eye_mask
    
    exp_sim = torch.exp(sim_matrix)
    exp_sim_no_diag = exp_sim * (1.0 - eye_mask)
    
    positive_sim = exp_sim_no_diag * positive_mask
    
    pos_sum = positive_sim.sum(dim=1, keepdim=True)
    all_sum = exp_sim_no_diag.sum(dim=1, keepdim=True)
    
    loss = -torch.log((pos_sum + 1e-8) / (all_sum + 1e-8)).mean()
    
    return loss
