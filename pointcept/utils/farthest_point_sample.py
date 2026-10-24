"""
Farthest Point Sampling (FPS) in arbitrary D-dimensional space using optimized CUDA kernels.
"""

import torch
import torch_cluster


def farthest_point_sample(xyz: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Farthest point sampling in arbitrary D-dimensional space using optimized CUDA kernels.
    
    Args:
        xyz: (N, D) point coordinates or embeddings
        num_samples: number of points to sample
    Returns:
        indices: (num_samples,) sampled indices
    """
    device = xyz.device
    N, D = xyz.shape
    
    if N <= num_samples:
        # If fewer points than requested, return all indices
        return torch.arange(N, dtype=torch.long, device=device)
    
    # fps expects (N, D) input and returns (num_samples,) indices
    ratio = num_samples / N
    indices = torch_cluster.fps(xyz, ratio=ratio)
    
    # Ensure we get exactly num_samples (fps may return slightly different count due to ratio rounding)
    if indices.numel() > num_samples:
        indices = indices[:num_samples]
    elif indices.numel() < num_samples:
        # Fallback: add random indices to reach num_samples
        remaining = num_samples - indices.numel()
        all_indices = torch.arange(N, dtype=torch.long, device=device)
        available = all_indices[~torch.isin(all_indices, indices)]
        if available.numel() > 0:
            extra = available[torch.randperm(available.numel(), device=device)[:remaining]]
            indices = torch.cat([indices, extra])
    
    return indices