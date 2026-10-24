"""
Discriminative Loss for Instance Embedding Learning

Reference: https://arxiv.org/abs/1708.02551
Pulls same-instance embeddings close, pushes different-instance apart.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch_scatter


class DiscriminativeLoss(nn.Module):
    """
    Discriminative loss for instance embedding learning.
    Pulls same-instance embeddings close, pushes different-instance apart.
    
    Args:
        delta_var: within-instance margin (default: 0.5)
        delta_dist: between-instance margin (default: 1.5)
        norm: distance norm (default: 2 for L2)
        alpha: variance loss weight (default: 1.0)
        beta: distance loss weight (default: 1.0)
        gamma: regularization weight (default: 0.001)
    """
    def __init__(
        self,
        delta_var: float = 0.5,
        delta_dist: float = 1.5,
        norm: int = 2,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.001,
        clamp_max: float = 10.0,
        clamp_after_epoch: int = 0,
    ):
        super().__init__()
        self.delta_var = delta_var
        self.delta_dist = delta_dist
        self.norm = norm
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.clamp_max = clamp_max
        self.clamp_after_epoch = int(clamp_after_epoch)
    
    def forward(
        self,
        embeddings: torch.Tensor,
        instance_ids: torch.Tensor,
        epoch: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) embedding vectors
            instance_ids: (N,) instance IDs (must be >= 0)
        Returns:
            loss: scalar
        """
        if not hasattr(self, "_debug_once"):
            self._debug_once = False
        if not self._debug_once:
            with torch.no_grad():
                num_total = instance_ids.numel()
                num_neg = (instance_ids < 0).sum().item()
                num_zero = (instance_ids == 0).sum().item()
                num_pos = (instance_ids > 0).sum().item()
                min_id = instance_ids.min().item() if num_total > 0 else None
                max_id = instance_ids.max().item() if num_total > 0 else None
                print(
                    f"[DISC-DBG] instance_ids total={num_total} <0={num_neg} ==0={num_zero} >0={num_pos} min={min_id} max={max_id}"
                )
            self._debug_once = True
        # Filter out invalid instances (< 0)
        valid_mask = instance_ids >= 0
        if valid_mask.sum() == 0:
            # Return zero loss but maintain gradient connection
            return (embeddings.sum() * 0.0)
        
        embeddings = embeddings[valid_mask]
        instance_ids = instance_ids[valid_mask]

        if torch.isnan(embeddings).any() or torch.isinf(embeddings).any():
            raise RuntimeError("[DISC-DBG] embeddings contain NaN/Inf")
        if torch.isnan(instance_ids.float()).any() or torch.isinf(instance_ids.float()).any():
            raise RuntimeError("[DISC-DBG] instance_ids contain NaN/Inf")
        
        unique_ids, inverse_indices = torch.unique(instance_ids, return_inverse=True)
        C = unique_ids.numel()  # number of instances

        if inverse_indices.numel() > 0:
            min_inv = int(inverse_indices.min().item())
            max_inv = int(inverse_indices.max().item())
            if min_inv < 0 or max_inv >= C:
                raise RuntimeError(
                    f"[DISC-DBG] inverse_indices out of range: min={min_inv} max={max_inv} C={C}"
                )
        
        if C == 0:
            # Return zero loss but maintain gradient connection
            return (embeddings.sum() * 0.0)
        
        # Skip clusters with fewer than 2 points (prevents unstable variance/dist terms)
        counts = torch_scatter.scatter_sum(
            torch.ones_like(inverse_indices, dtype=embeddings.dtype),
            inverse_indices,
            dim=0,
        )
        valid_point_mask = counts[inverse_indices] >= 2
        if valid_point_mask.sum() == 0:
            return (embeddings.sum() * 0.0)

        embeddings = embeddings[valid_point_mask]
        instance_ids = instance_ids[valid_point_mask]
        unique_ids, inverse_indices = torch.unique(instance_ids, return_inverse=True)
        C = unique_ids.numel()

        # Compute cluster means in parallel using scatter_mean (single GPU kernel)
        means = torch_scatter.scatter_mean(embeddings, inverse_indices, dim=0)  # (C, D)
        
        # Variance loss (pull points to cluster center)
        # Broadcast means to all points: means[inverse_indices] -> (N, D)
        expanded_means = means[inverse_indices]  # (N, D)
        if self.norm == 2:
            diff = torch.norm(embeddings - expanded_means, p=2, dim=1)  # (N,)
        else:
            diff = torch.norm(embeddings - expanded_means, p=self.norm, dim=1)
        
        # Clamp and square
        clamped_diff = torch.clamp(diff - self.delta_var, min=0).pow(2)  # (N,)
        
        # Average per cluster using scatter
        var_loss = torch_scatter.scatter_mean(clamped_diff, inverse_indices, dim=0).mean()  # scalar
        
        # Distance loss (push cluster centers apart) - vectorized pairwise distances
        dist_loss = torch.zeros((), device=embeddings.device)
        if C > 1:
            # Compute all pairwise distances at once: (C, 1, D) - (1, C, D) -> (C, C, D)
            means_i = means.unsqueeze(1)  # (C, 1, D)
            means_j = means.unsqueeze(0)  # (1, C, D)
            
            if self.norm == 2:
                pairwise_dist = torch.norm(means_i - means_j, p=2, dim=2)  # (C, C)
            else:
                pairwise_dist = torch.norm(means_i - means_j, p=self.norm, dim=2)
            
            # Extract upper triangle (i < j) to avoid double counting and diagonal
            triu_indices = torch.triu_indices(C, C, offset=1, device=embeddings.device)
            pairwise_dist_upper = pairwise_dist[triu_indices[0], triu_indices[1]]  # (C*(C-1)/2,)
            
            # Clamp and square
            dist_loss = torch.clamp(2 * self.delta_dist - pairwise_dist_upper, min=0).pow(2).mean()
        
        # Regularization loss (prevent cluster centers from drifting too far)
        if self.norm == 2:
            reg_loss = torch.norm(means, p=2, dim=1).mean()
        else:
            reg_loss = torch.norm(means, p=self.norm, dim=1).mean()
        
        loss = self.alpha * var_loss + self.beta * dist_loss + self.gamma * reg_loss
        if epoch is not None and epoch >= self.clamp_after_epoch:
            loss = torch.clamp(loss, max=self.clamp_max)
        
        # Store components for optional access
        self._last_components = {
            "var_loss": var_loss.detach(),
            "dist_loss": dist_loss.detach() if isinstance(dist_loss, torch.Tensor) else torch.tensor(0.0, device=embeddings.device),
            "reg_loss": reg_loss.detach(),
        }
        
        return loss
    
    def get_last_components(self):
        """Get individual loss components from the last forward pass."""
        return getattr(self, '_last_components', {})